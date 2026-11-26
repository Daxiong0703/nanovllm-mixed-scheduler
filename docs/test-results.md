# 本地测试与实测记录

初始实验日期：2026-11-16；策略档复核日期：2026-11-20；服务化 GPU 复核日期：2026-11-24；跨项目全链路日期：2026-11-25。本地机器记录见 `reports/environment.json`；首轮云端机器与完整依赖记录见 `artifacts/cloud-rtx4090-2026-11-16/reports/`，新实例环境见 `reports/environment-new4090-2026-11-24.json`，全链路环境快照见 `reports/environment-gpu-e2e-2026-11-25.json`。

## 正确性测试

命令：

```powershell
python -m unittest discover -s tests -v
```

当前代码结果：13/13 通过（2026-11-25 本机复跑 0.031 秒）。其中 8 项覆盖短请求绕过长请求、decode 进度上界、老化防饥饿、不可分配大请求不阻塞小请求、完成后 KV blocks 全部释放、对空闲 Nano-vLLM 引擎的安全调度器替换，以及两个命名策略档的显式差异与 `balanced` 更早提升老化长请求；2 项验证旧报告确定性标记为 `latency` 并拒绝混合不同策略档；新增 3 项验证服务批量顺序与运行指标、空闲期策略切换、非法参数和已占用 KV blocks 的拒绝路径。2026-11-16 回收到云端的历史代码版本当时是 6/6；新增用例均为 CPU 确定性测试，不构成新的 GPU 性能数据。

## CPU 控制面基准

命令：

```powershell
python scripts/benchmark_control_plane.py --requests 250 --rounds 5
```

负载：250 个请求，短长比例 4:1；短 prompt 32–80 / 输出 16 tokens，长 prompt 1024–1536 / 输出 64 tokens。每轮使用 512 token batch budget、64 sequences 上限。这里只运行 Python 调度与 KV block 状态替身，没有模型和 GPU。

修复前原始数据：`reports/control-plane-benchmark-initial.json`。

- 上游参考调度 `schedule()` 每轮均值：15.68–19.21 微秒。
- 自适应调度每轮均值：113.72–122.04 微秒。
- 定位结果：批内每选择一个请求都重新扫描队列，近似二次复杂度。

将选择过程改为每步只排序一次、完成后批量移除，复测数据见 `reports/control-plane-benchmark.json`：

- 上游参考调度 `schedule()` 每轮均值：15.36–19.96 微秒。
- 自适应调度每轮均值：36.85–47.18 微秒。
- 自适应策略仍有约 20–30 微秒/步的额外控制面开销，并且因为分块与阶段交替，本负载执行 358 个调度步，上游为 305 步。

这些数字是当前 Windows/CPython 环境的真实墙钟测量，波动明显。它们只能说明控制面成本，不能推导 TTFT、ITL、吞吐或 GPU 利用率收益。

## GPU 数据

已完成两次冷启动冒烟运行和三组带独立预热的正式配对实验。下文先保留故障与冒烟过程，再给出正式结果；可重算汇总见 `docs/gpu-comparison.md`。

云端环境实测：优云智算单卡 NVIDIA GeForce RTX 4090（24,564 MiB），Ubuntu 22.04，Python 3.10.16，PyTorch 2.7.0+cu126，CUDA Toolkit 12.6，Triton 3.3.0，FlashAttention 2.8.3，Nano-vLLM 0.2.0（提交 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`）。`torch.cuda.is_available()` 为 `True`，核心包导入正常。

首次模型初始化暴露了依赖下界不充分：Nano-vLLM 声明的 `transformers>=4.51.0` 在 4.51.3 中仍只有 `torch_dtype`，但锁定提交读取 `hf_config.dtype`，导致初始化在进入推理前失败。将 Transformers 固定为 4.57.3 后，Qwen3Config 的 `dtype` 实测为 `torch.float16`，兼容检查通过；失败尝试未产生性能数据。

同一云端环境再次运行正确性测试，6/6 通过（0.003 秒）。这个耗时仅是 CPU 单元测试墙钟时间，不能作为 GPU 性能结论。

`scripts/benchmark_gpu.py` 已采集逐请求 TTFT、ITL、吞吐、CUDA Event、KV block 与显存；正式实验对 upstream/adaptive 使用相同 seed 与负载交叉运行三组。

### 新实例常驻服务 GPU 复核（2026-11-24）

在另一台实际分配到的单卡 NVIDIA GeForce RTX 4090（24,564 MiB）实例上重新部署当前代码。环境快照记录 Python 3.10.16、PyTorch 2.7.0+cu126、CUDA runtime 12.6、Triton 3.3.0、FlashAttention 2.8.3、Transformers 4.57.3 和 Nano-vLLM 0.2.0；锁定的 Nano-vLLM 提交仍为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`。当前代码在该实例上 13/13 单元测试通过（0.006 秒），随后下载并加载 Qwen3-0.6B。

服务启动前用 upstream 做了 1 个非计时预热请求和 5 个计时请求的真实 GPU 冒烟：共输出 105 tokens，墙钟 3.013595 秒，34.842108 token/s；TTFT p50/p95 为 1398.950/1399.064 ms，ITL p50/p95 为 32.523/33.620 ms，PyTorch 峰值分配 22,115,566,080 bytes，KV block 峰值 10。完整逐请求与 CUDA Event 数据位于 `reports/gpu-service-smoke-upstream-new4090.json`，文件 SHA-256 为 `0F2F87CEE2D3B0755499085F8F134AE8FD4832DAB5EB6420671947DF1A738FC4`。这是一轮服务部署前的冒烟证据，不是新的策略配对实验。

随后以同一模型启动常驻 FastAPI 服务，`GET /health/ready` 返回 ready，服务实际处理两次 `POST /v1/generate-batch` 并均返回 HTTP 200；一次选择 `upstream`，另一次在引擎空闲且 KV blocks 释放后切换到 `latency`。服务日志已保存为 `reports/gpu-service-new4090-2026-11-24.txt`。两次请求的运行顺序包含冷启动和热启动差异，因此其延迟不能用于比较两种策略的优劣；本节只证明当前代码能够在真实 Nano-vLLM/CUDA 引擎上启动常驻服务、完成推理和安全切换策略。

项目二 Worker 随后以 `MODEL_BACKEND=nano_vllm` 连接该服务并通过健康检查。实例曾因关机归还 GPU 而暂时无法补跑最终任务，但在 2026-11-25 恢复 RTX 4090 后已完成最后一条真实链路。

### 跨项目真实 GPU 全链路（2026-11-25）

项目二七服务环境中的控制面提交任务 `a907b78e-ccdb-4857-8090-44c93a393da1`，状态依次为 `QUEUED -> DISPATCHED -> COMPLETED`。RabbitMQ 将任务交给 FastAPI Worker，Worker 经 SSH 隧道调用本项目的 Qwen3-0.6B 服务，服务日志记录一次 `POST /v1/generate-batch` HTTP 200，随后结果成功回调控制面。

两条预测均返回 `scheduler_policy=latency`、16 个输出 token 和 `peak_kv_blocks=2`；模型内部 TTFT 为 1,239.708/1,239.589 ms，总耗时为 1,742.075/1,741.956 ms，脚本观察的平台墙钟为 2,734.0 ms。平台原始报告保存在配套仓库 `multitenant-llm-platform` 的 `reports/gpu-e2e-2026-11-25.json`，服务日志位于 `../reports/gpu-service-e2e-2026-11-25.txt`。这只有两条功能样本，且经历单次运行状态，不用于与 upstream 比较，也不外推为平台吞吐或模型质量。

### 上游调度器冒烟运行（非正式对比）

Qwen3-0.6B、5 个请求、固定 seed 7、`max_model_len=2048`、`max_num_batched_tokens=2048`、`max_num_seqs=16` 的首次端到端运行成功：105 个输出 token，墙钟 9.993503 秒，10.506826 token/s；TTFT p50/p95 为 4700.505/4700.614 ms，ITL p50/p95 为 32.895/52.990 ms，PyTorch 峰值分配 22,152,696,832 bytes，KV block 峰值 10。

这组数据包含明显的冷启动/懒编译尖峰：唯一 prefill step 为 4700.292 ms，decode 中另有一个 3735.531 ms 尖峰。因此它只证明模型、CUDA 内核、Nano-vLLM 与采集脚本端到端可运行，不作为 upstream/adaptive 性能结论。原始完整 JSON 已回收到 `artifacts/cloud-rtx4090-2026-11-16/reports/gpu-smoke-upstream.json`。

### 自适应调度器冒烟运行（非正式对比）

同样配置下，自适应调度器也完成 5 个请求和 105 个输出 token：墙钟 5.399796 秒，19.445178 token/s；TTFT p50/p95 为 1992.393/2260.576 ms，ITL p50/p95 为 33.011/70.115 ms，PyTorch 峰值分配 22,121,019,904 bytes，KV block 峰值 10。

该轮仍包含冷启动/懒编译：首个 prefill step 为 1992.174 ms，decode 中有一个 1645.061 ms 尖峰。它证明自适应调度器能够接管真实引擎并完整回收资源，但不能与上一轮按 19.45/10.51 token/s 直接得出提升结论。基准脚本因此新增独立、非计时的预热负载，并在预热后检查已占用 KV blocks 必须为零；正式数据将使用新脚本交叉重复运行。

### 正式交叉对照：第 1 组（seed 7）

两种策略都完成 100 个请求和 2076 个输出 token，使用 5 个非计时预热请求；计时数据中不再出现秒级懒编译尖峰。相对 upstream，adaptive 的吞吐为 712.550 对 731.088 token/s（-2.54%），TTFT p50 为 123.787 对 401.898 ms（-69.20%），TTFT p95 为 878.312 对 686.501 ms（+27.94%），ITL p50 为 44.649 对 33.023 ms（+35.21%），ITL p95 为 69.622 对 73.628 ms（-5.44%），KV block 峰值为 148 对 189（-21.69%）。PyTorch 峰值分配增加 7,155,200 bytes（+0.03%），应视为近似持平。

单组结果只说明当前策略把资源与延迟向短请求首 token 倾斜，同时牺牲部分中位 ITL 和尾部 TTFT；尚不能形成最终结论。第 2 组将反转运行顺序，第 3 组再次交叉，以降低次序和温度漂移影响。类别级差异将在回收原始 JSON 后按 long/short 分开计算。

### 正式交叉对照：第 2 组（seed 17，反向顺序）

两种策略都完成 100 个请求和 2055 个输出 token。相对 upstream，adaptive 的吞吐为 674.748 对 748.891 token/s（-9.90%），TTFT p50 为 124.444 对 392.277 ms（-68.28%），TTFT p95 为 891.307 对 668.248 ms（+33.38%），ITL p50 为 33.709 对 32.005 ms（+5.32%），ITL p95 为 68.971 对 45.197 ms（+52.60%），KV block 峰值为 139 对 194（-28.35%）。PyTorch 峰值分配增加 4,669,440 bytes（+0.02%），仍视为近似持平。

第 2 组复现了 TTFT p50 大幅改善、吞吐略降到明显下降、TTFT p95 变差和 KV 峰值下降的方向；ITL p95 与第 1 组方向相反，因此不能声称尾部 ITL 改善。

### 正式交叉对照：第 3 组（seed 27）及三组汇总

第 3 组两种策略都完成 100 个请求和 2086 个输出 token。相对 upstream，adaptive 的吞吐为 675.009 对 735.141 token/s（-8.18%），TTFT p50 为 144.767 对 416.088 ms（-65.21%），TTFT p95 为 907.078 对 695.236 ms（+30.47%），ITL p50 为 39.853 对 32.655 ms（+22.04%），ITL p95 为 70.315 对 45.415 ms（+54.83%），KV block 峰值为 139 对 190（-26.84%）；显存仍近似持平。

三组配对变化的算术平均（括号内为配对中位数）：吞吐 -6.87%（-8.18%），墙钟 +7.50%（+8.91%），TTFT p50 -67.56%（-68.28%），TTFT p95 +30.60%（+30.47%），ITL p50 +20.86%（+22.04%），ITL p95 +34.00%（+52.60%），KV block 峰值 -25.63%（-26.84%），PyTorch 峰值分配 +0.03%（+0.03%，视为持平）。

可复现结论是：当前策略显著改善中位首 token 延迟并降低 KV block 峰值，但以较低吞吐、更差的尾部 TTFT 和更差的中位 ITL 为代价；ITL p95 仅一组改善、两组显著退化，不能声称改善。逐请求重算进一步确认：短请求 TTFT p50/p95 平均下降 84.48%/70.17%，长请求 TTFT p50/p95 平均上升 75.59%/57.82%。该结论仅适用于本页记录的单卡 RTX 4090、Qwen3-0.6B、100 请求合成混合负载与参数配置。
