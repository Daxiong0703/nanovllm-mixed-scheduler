# 实现进度与限制

更新日期：2026-11-25（Asia/Shanghai）。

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
- [x] 建立 RTX 4090 云端环境并验证 CUDA、PyTorch、FlashAttention 与 Nano-vLLM 核心导入。
- [x] 在云端环境复跑正确性测试，6/6 通过。
- [x] 下载并验证 Qwen3-0.6B，完成 upstream/adaptive 端到端冒烟运行。
- [x] 增加非计时预热和预热后 KV block 泄漏检查，排除首次懒编译尖峰。
- [x] 使用 seed 7/17/27 完成三组交叉顺序 GPU 配对实验；每组请求数和输出 token 数严格一致。
- [x] 回收逐请求原始 JSON、云端环境和完整依赖快照，并完成 long/short 分类重算。
- [x] 固化已实测的 `latency` 档，并增加更强 aging 的 `balanced` 候选、CLI 入口和确定性公平性测试。
- [x] 新增可独立启动的 FastAPI 批量推理服务，支持空闲期切换 `upstream`、`latency`、`balanced` 并返回逐请求真实运行指标。
- [x] 与项目二共享模型后端、调度策略和运行指标契约；服务运行时保持批内顺序并在每批结束检查 KV block 全部释放。
- [x] 当前代码本机测试 13/13 通过；新增用例验证服务批量顺序、策略安全切换、参数边界和 KV block 泄漏保护。
- [x] 在新分配的 RTX 4090 实例上重建锁定环境，当前代码云端 13/13 测试通过，并重新下载、加载 Qwen3-0.6B。
- [x] 用当前代码完成 5 请求 upstream GPU 冒烟，保存逐请求、CUDA Event、显存和 KV block 原始 JSON 及 SHA-256。
- [x] 在真实 Nano-vLLM/CUDA 引擎上启动常驻 FastAPI 服务；健康检查和两次批量推理均返回 HTTP 200，空闲期从 `upstream` 切换到 `latency` 成功。
- [x] 将新实例环境、GPU 冒烟和服务日志回收到本地仓库，实例即使释放也不会丢失本轮证据。
- [x] 完成项目二控制面、RabbitMQ、Worker、Nano-vLLM GPU 服务和结果回调的真实全链路任务，原始报告与服务日志已回收。

## 当前环境限制

### 本地开发环境

| 项目 | 实测状态 | 影响 |
|---|---|---|
| Python | 3.11.9 | 满足 Nano-vLLM 声明的 Python 范围 |
| PyTorch | 2.11.0+cpu | 只能跑 CPU 测试，不能加载 Nano-vLLM CUDA runner |
| NVIDIA/CUDA | `nvidia-smi`、`nvcc` 均不存在 | 不能产生真实 TTFT/ITL/吞吐/显存结论 |
| Docker | Engine 29.9.3 / Compose 5.7.0 可用 | 可运行项目二；本机仍没有 NVIDIA CUDA 设备 |
| Java/Maven | JDK 21.0.9 / Maven 3.10.1 可用 | 不影响项目一，可构建项目二控制面 |
| MySQL/Redis/RabbitMQ | 已通过 Compose 实际运行 | 不影响项目一 |
| WSL | WSL2 / Linux 容器后端可用 | 可运行普通容器，不能替代缺失的本机 NVIDIA GPU |

### 已完成的云端测试环境

| 项目 | 实测状态 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，24,564 MiB |
| 系统 | Ubuntu 22.04 / Linux 6.12.101 |
| Python | 3.10.16 |
| PyTorch / CUDA | 2.7.0+cu126 / CUDA Toolkit 12.6 |
| Triton / FlashAttention | 3.3.0 / 2.8.3 |
| Transformers | 4.57.3（4.51.3 与锁定 Nano-vLLM 的 `dtype` 接口不兼容） |
| Nano-vLLM | 0.2.0，提交 `bb823b3e06983d71485a8e1f23715ebd87d98ef8` |

## 当前联调状态与边界

- 云平台的“关机不收费”会把 GPU 归还共享资源池，不等于保留卡；后续复测仍应先确认库存。
- 2026-11-25 项目二 Worker 以 `nano_vllm` 后端连接本服务，真实任务 `a907b78e-ccdb-4857-8090-44c93a393da1` 经 RabbitMQ 投递、RTX 4090 推理并成功回调，跨项目功能链路已完成。
- 本次只有两条功能样本，不构成新的吞吐、容量、模型质量或策略性能结论；正式调度结论仍只来自三组同机配对实验。

## 可选扩展（不阻塞已有结论）

1. 对 `balanced` 策略做新的同机、同 trace、同 seed 配对复测；当前 `latency` 策略已有完整诚实结论，这项只用于评价更强公平性的取舍。
2. 若要评估平台容量，另设计多轮真实模型负载测试；不能把当前两条功能任务当作容量数据。
