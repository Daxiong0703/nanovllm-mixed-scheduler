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
- [x] 建立 RTX 4090 云端环境并验证 CUDA、PyTorch、FlashAttention 与 Nano-vLLM 核心导入。
- [x] 在云端环境复跑正确性测试，6/6 通过。
- [x] 下载并验证 Qwen3-0.6B，完成 upstream/adaptive 端到端冒烟运行。
- [x] 增加非计时预热和预热后 KV block 泄漏检查，排除首次懒编译尖峰。
- [x] 使用 seed 7/17/27 完成三组交叉顺序 GPU 配对实验；每组请求数和输出 token 数严格一致。
- [x] 回收逐请求原始 JSON、云端环境和完整依赖快照，并完成 long/short 分类重算。

## 当前环境限制

### 本地开发环境

| 项目 | 实测状态 | 影响 |
|---|---|---|
| Python | 3.11.9 | 满足 Nano-vLLM 声明的 Python 范围 |
| PyTorch | 2.11.0+cpu | 只能跑 CPU 测试，不能加载 Nano-vLLM CUDA runner |
| NVIDIA/CUDA | `nvidia-smi`、`nvcc` 均不存在 | 不能产生真实 TTFT/ITL/吞吐/显存结论 |
| Docker | 未安装 | 项目二暂不能本机 Compose 联调 |
| Java/Maven/Gradle | 未安装 | 项目二 Spring Boot 暂不能本机构建 |
| MySQL/Redis/RabbitMQ | 未安装 | 项目二依赖服务暂不能本机联调 |
| WSL | 未安装发行版 | 当前不能用本地 Linux CUDA/容器路线 |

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

## 待完成

- [ ] 基于实测取舍决定是否增加“balanced”策略档位并进行一轮新的 GPU 配对复测；未复测前不填写任何收益数字。
- [ ] 完成用户讲解与修改练习后再整理简历表述。

## 需要用户决策（不阻塞本地实现）

1. 项目一是否追加一次 balanced 策略 GPU 复测；当前 latency 策略已经有完整诚实结论，追加测试只用于改善长请求公平性。
2. 是否允许安装 Docker Desktop 与 JDK 21；这会影响项目二本机联调路线。
