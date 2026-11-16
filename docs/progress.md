# 实现进度与限制

更新日期：2026-11-16（Asia/Shanghai）。

## 已完成

- [x] 阅读原实施手册、启动提示和验收清单，确认旧工程与新目标不同。
- [x] 保护旧工程，在 `projects/` 下建立独立双项目结构。
- [x] 盘点本机 Python、PyTorch、GPU、CUDA、Docker、Java 与中间件环境。
- [x] 锁定 Nano-vLLM 上游仓库与提交。
- [x] 梳理 `LLMEngine -> Scheduler -> BlockManager -> ModelRunner` 链路。
- [x] 实现可接入上游的自适应分阶段调度器。
- [x] 实现短请求优先、老化、prefill 分块、decode 进度上界与事件记录。
- [x] 建立不依赖 CUDA 的资源/状态测试替身和单元测试。
- [x] 建立 CPU 控制面真实耗时基准与 GPU 端到端测量入口。
- [x] 首轮基准发现队列重复扫描；保留修复前报告并将选择过程从近似二次扫描改为每步一次排序。
- [x] 修复后 5 轮控制面基准已保存；详细数字见 `docs/test-results.md`。

## 当前环境限制

| 项目 | 实测状态 | 影响 |
|---|---|---|
| Python | 3.11.9 | 满足 Nano-vLLM 声明的 Python 范围 |
| PyTorch | 2.11.0+cpu | 只能跑 CPU 测试，不能加载 Nano-vLLM CUDA runner |
| NVIDIA/CUDA | `nvidia-smi`、`nvcc` 均不存在 | 不能产生真实 TTFT/ITL/吞吐/显存结论 |
| Docker | 未安装 | 项目二暂不能本机 Compose 联调 |
| Java/Maven/Gradle | 未安装 | 项目二 Spring Boot 暂不能本机构建 |
| MySQL/Redis/RabbitMQ | 未安装 | 项目二依赖服务暂不能本机联调 |
| WSL | 未安装发行版 | 当前不能用本地 Linux CUDA/容器路线 |

## 待完成

- [ ] 在云 GPU 安装锁定上游、CUDA 版 PyTorch、Triton、FlashAttention 与 Qwen3-0.6B。
- [ ] 用同一 trace 分别运行 upstream / adaptive，至少重复 3 轮并保留原始 JSON。
- [ ] 检查输出 token 数一致、请求全部成功、KV block 峰值与缓存状态一致。
- [ ] 根据真实结果调整策略；如退化，保留退化数据并解释适用边界。
- [ ] 完成用户讲解与修改练习后再整理简历表述。

## 需要用户决策（不阻塞本地实现）

1. 云 GPU 调研已完成：单卡 RTX 4090 24GB，目标消费不超过 35 元，硬上限 50 元；详见 `docs/gpu-budget.md`。
2. 首选极智算按量实例，结算页价格或镜像不合适时使用 AutoDL。实际购买仍需用户自行登录、实名和充值。
3. 是否允许安装 Docker Desktop 与 JDK 21；这会影响项目二本机联调路线。
