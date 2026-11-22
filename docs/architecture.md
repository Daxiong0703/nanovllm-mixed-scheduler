# 架构与算法边界

## 1. 上游基线

锁定上游：`GeeeekExplorer/nano-vllm@bb823b3e06983d71485a8e1f23715ebd87d98ef8`。

请求经 `LLMEngine` 进入 `Scheduler`。调度器维护 `waiting` 与 `running` 两个队列，通过 `BlockManager` 分配分页 KV Cache，再将一个步骤交给 `ModelRunner`。当前上游的 `ModelRunner.run(seqs, is_prefill)` 用一个布尔值区分整个步骤是 prefill 还是 decode，因此本项目首版不宣称支持同一 GPU batch 内的混合阶段执行。

上游调度器先尽量调度 waiting prefill；只有本步没有任何 prefill 时才执行 decode。长 prompt 被分块后，仍可能连续占用多个 prefill 步骤。持续到来的短请求也可能推迟已有 decode，形成 ITL 尾延迟。

## 2. 本项目改动

`AdaptivePhaseScheduler` 保留 `(seqs, is_prefill)` 接口，改动集中在控制面：

1. **有界 prefill 连续步数**：有 decode 可运行时，最多连续执行指定数量的 prefill 步骤，随后强制一次 decode。
2. **prefill 分块**：每个请求每步最多消费 `prefill_chunk_tokens`，限制单个长 prompt 的连续占用。
3. **短剩余优先**：在 waiting 集合中优先调度剩余 prompt 较短的请求，降低短请求 TTFT。
4. **老化**：等待每增加一步，就从优先分数中扣减固定 token 权重；长请求最终进入高优先级，避免永久饥饿。
5. **跳过不可分配请求**：一个暂时无法放入 KV Cache 的大请求不阻塞后面能放入的小请求。
6. **决策事件**：保留有限数量的阶段、序列、token 预算和 KV block 使用记录。

## 3. 正确性边界

- KV block 分配、释放、抢占和完成条件沿用上游语义。
- CPU 合成测试验证的是状态与资源不变量，不是模型性能。
- `UpstreamReferenceScheduler` 是锁定上游调度代码的可测试转写，只用于对照，来源与许可证已标注。
- 真实 TTFT、ITL、吞吐和显存必须由 `scripts/benchmark_gpu.py` 在 NVIDIA GPU 上产生。
- GPU 对照必须使用同一机器、模型、权重、精度、请求 trace、随机种子与引擎参数，分别运行上游与自适应策略；不能把 CPU 控制面耗时当作推理收益。

## 4. 数据流

```text
请求 trace
   -> Nano-vLLM LLMEngine
      -> AdaptivePhaseScheduler
         -> waiting: 短剩余优先 + aging
         -> running: decode 步数上界
         -> BlockManager: KV blocks
      -> ModelRunner: 本步 prefill 或 decode
   -> 原始逐请求 token 时间戳 + CUDA Events + KV block 峰值
   -> JSON 报告
```

## 5. 实测后的策略边界

三组 RTX 4090 配对实验表明，当前默认策略不是无代价的“全面加速”，而是短请求优先的服务等级策略：短请求 TTFT p50/p95 平均下降 84.48%/70.17%，但长请求 TTFT p50/p95 平均上升 75.59%/57.82%。整体输出吞吐平均下降 6.87%，KV block 峰值平均下降 25.63%。

这与机制一致：短剩余优先让 80 个短 prompt 更早完成 prefill，20 个长 prompt 依靠 aging 最终获得进展，但首 token 被推后。长请求的“每请求平均 ITL”反而略有改善，说明主要代价集中在进入 decode 之前，而不是进入 decode 之后；整体 token 级 ITL 与每请求平均 ITL 的统计口径不同，不能混为一谈。

因此默认实现应描述为 `latency-oriented`。如果产品 SLO 要求约束长请求 TTFT，需要提高 aging 强度或增加长请求 prefill 配额，并重新做相同配对 GPU 实验；在实测前不能宣称 balanced 档位有效。

代码中的 `balanced` 候选只把 `aging_tokens_per_step` 从 64 提高到 256，其他阶段边界保持不变。CPU 测试能证明它在持续短请求压力下更早提升老化长请求，但不能证明真实 TTFT、ITL 或吞吐改善；这些仍需 GPU 配对实验。

## 6. 服务化集成边界

`service_runtime.py` 在单个 Nano-vLLM 引擎外增加串行访问边界：同一批 prompts 一次性进入 scheduler，逐步调用 `step()` 并记录每条 sequence 的首 token 和后续 token 时间。`service.py` 只负责 HTTP 校验、可选 Bearer 鉴权和进程内互斥，不改变调度器算法。

切换策略前必须同时满足 `waiting`、`running` 为空且 `used_block_ids` 为零。`latency` 与 `balanced` 通过 `replace_scheduler` 复用同一 BlockManager；返回 `upstream` 时恢复启动时保存的原调度器。每批结束再次检查 KV blocks 为零，发现泄漏直接失败，不带病处理下一批。

服务返回的 TTFT/ITL 是服务进程内部的 token 观察时间，不包含调用方到服务的网络往返、RabbitMQ 排队和控制面耗时。项目二会把这些运行指标保存在任务结果中；端到端平台延迟仍需另行测量，两个口径不能混用。
