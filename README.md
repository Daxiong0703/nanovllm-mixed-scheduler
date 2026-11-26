# Nano-vLLM 长短请求混合负载调度优化

> Adaptive mixed-workload scheduling for Nano-vLLM, with reproducible RTX 4090 benchmarks and a FastAPI serving layer.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%204090-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![CPU tests](https://github.com/Daxiong0703/nanovllm-mixed-scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/Daxiong0703/nanovllm-mixed-scheduler/actions/workflows/ci.yml)

本项目针对 Nano-vLLM 在长 prompt、短 prompt 与正在 decode 的请求共同存在时的调度问题，实现一个与当前上游接口兼容的自适应分阶段调度器，并提供 CPU 正确性测试、控制面实测和真实 GPU 基准脚本。

当前状态：**核心调度代码、CPU 测试和 RTX 4090 三组 GPU 配对实验均已完成，批量推理 HTTP 服务也已接入项目二并完成真实 GPU 全链路任务。** 当前策略是面向短请求 TTFT 的明确取舍：短请求 TTFT p50 平均下降 84.48%、KV block 峰值平均下降 25.63%，同时整体吞吐平均下降 6.87%，长请求 TTFT p95 平均上升 57.82%。所有数字都由仓库内原始 JSON 重算得到，不宣称全面提升或统计显著性。

仓库提供两个显式策略档位：`latency` 是上述 RTX 4090 实测使用的配置；`balanced` 通过更强 aging 更早提升长请求优先级，目前只有确定性调度测试，**尚无 GPU 性能结论**。

## 核心结果

单张 RTX 4090、Qwen3-0.6B、100 个合成长短请求，使用 seed 7/17/27 完成三组 upstream/adaptive 配对实验：

| 指标 | Adaptive 相对 upstream | 解释 |
|---|---:|---|
| 短请求 TTFT p50 | **-84.48%** | 短请求首 token 显著提前 |
| 短请求 TTFT p95 | **-70.17%** | 尾部短请求等待下降 |
| KV block 峰值 | **-25.63%** | 峰值 KV 资源占用下降 |
| 总输出吞吐 | **-6.87%** | 面向交互延迟的主要代价 |
| 长请求 TTFT p95 | **+57.82%** | 长请求首 token 被推迟 |

项目完整保留原始 JSON、环境快照与重算脚本；详细口径见 [GPU 配对对照分析](docs/gpu-comparison.md)。

## 目录

```text
src/nv_scheduler/
  adaptive_scheduler.py   核心调度器
  integration.py          替换空闲 Nano-vLLM 引擎调度器
  policy.py               策略参数与事件结构
  reference_scheduler.py  锁定上游的 CPU 对照实现
  synthetic.py            CPU 状态/KV block 测试替身
  service_runtime.py      串行 GPU 引擎、策略切换和逐请求运行指标
  service.py              FastAPI 批量推理接口与可选 Bearer 鉴权
scripts/
  benchmark_control_plane.py  本机真实控制面耗时
  benchmark_gpu.py            云 GPU 端到端 TTFT/ITL/吞吐/显存
  analyze_gpu_results.py      校验配对并重算整体/长短请求指标
  serve.py                    启动 GPU 推理服务
tests/
  test_adaptive_scheduler.py  正确性与进度保证
  test_service_runtime.py     无 GPU 的服务运行时与策略切换测试
docs/
  architecture.md            架构、算法和诚实边界
  gpu-comparison.md           三组真实 GPU 配对分析
  progress.md                环境、进度与待决策项
artifacts/
  cloud-rtx4090-2026-11-16/  云端原始 JSON、环境与依赖快照
```

## 本机复现

不安装 Nano-vLLM、不需要 GPU即可运行核心测试：

```powershell
cd nanovllm-mixed-scheduler
python -m unittest discover -s tests -v
python scripts/benchmark_control_plane.py --requests 250 --rounds 5
```

控制面报告只衡量 Python 调度决策与状态更新开销。它可以发现算法本身过慢，但不能回答模型吞吐是否提升。

## GPU 对照实验

在 Linux + NVIDIA GPU 环境中，安装 `upstream.lock.json` 指定提交及其依赖，然后对两种策略使用完全相同的参数：

```bash
python scripts/benchmark_gpu.py \
  --model /models/Qwen3-0.6B \
  --scheduler upstream \
  --requests 100 \
  --warmup-requests 5 \
  --seed 7 \
  --output reports/gpu-upstream-run1.json

python scripts/benchmark_gpu.py \
  --model /models/Qwen3-0.6B \
  --scheduler adaptive \
  --adaptive-preset latency \
  --requests 100 \
  --warmup-requests 5 \
  --seed 7 \
  --output reports/gpu-adaptive-run1.json
```

脚本先运行不计时预热并检查 KV block 全部释放，再保存逐请求 TTFT/平均 ITL、总输出吞吐、PyTorch 峰值显存、KV block 峰值和每步 CUDA Event 时长。正式结论使用相同 seed 配对、三组交叉顺序运行，并检查请求数、输出 token 数和配置一致。

从原始报告重算结果：

```bash
python scripts/analyze_gpu_results.py \
  --input-dir artifacts/cloud-rtx4090-2026-11-16/reports \
  --json-output reports/gpu-comparison.json \
  --markdown-output docs/gpu-comparison.md
```

完整数字与解释边界见 [GPU 配对对照分析](docs/gpu-comparison.md)。

## 作为项目二的 GPU 推理服务

在已安装锁定 Nano-vLLM、PyTorch 与 CUDA 的 Linux GPU 环境中：

```bash
python -m pip install -e ".[service]"
export NANOVLLM_SERVICE_API_KEY=replace-with-a-random-token
python scripts/serve.py \
  --model /workspace/models/Qwen3-0.6B \
  --port 8001 \
  --max-model-len 2048 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 128
```

服务暴露 `GET /health/ready` 和 `POST /v1/generate-batch`。每批请求在一个引擎内共同调度，可选择 `upstream`、`latency` 或 `balanced`，返回每条请求的 TTFT、平均 ITL、总耗时、输入/输出 token 数与批次 KV block 峰值。策略只会在引擎空闲且 KV blocks 全部释放时切换，请求通过进程内锁串行进入 GPU 引擎。

该服务除 CPU 替身测试外，已在 2026-11-24 的真实 RTX 4090、Nano-vLLM 0.2.0、Qwen3-0.6B 环境中启动并完成验证：ready 健康检查成功，两次真实 `POST /v1/generate-batch` 均返回 HTTP 200，且在引擎空闲和 KV blocks 释放后从 `upstream` 切换到 `latency` 成功。新环境、GPU 冒烟 JSON 与服务日志分别保存在 `reports/environment-new4090-2026-11-24.json`、`reports/gpu-service-smoke-upstream-new4090.json` 和 `reports/gpu-service-new4090-2026-11-24.txt`。两次 HTTP 调用分别经历冷/热状态，不能当作策略性能对比；既有正式性能结论仍只来自 `artifacts/cloud-rtx4090-2026-11-16/` 中的三组配对实验。

2026-11-25 实例恢复 RTX 4090 后，配套仓库 [`multitenant-llm-platform`](https://github.com/Daxiong0703/multitenant-llm-platform) 的 Worker 再次切换到该 `nano_vllm` 服务，并完成“控制面提交 -> RabbitMQ -> Worker -> GPU -> 结果回调”真实任务。任务 `a907b78e-ccdb-4857-8090-44c93a393da1` 到达 `COMPLETED`，两条结果均携带实际 `latency` 策略、TTFT、ITL、token 数和 KV block 峰值。平台原始报告保存在配套仓库的 `reports/gpu-e2e-2026-11-25.json`，本服务日志位于 `reports/gpu-service-e2e-2026-11-25.txt`。该运行只作为跨项目功能证据，不加入策略性能对比。

如需复测 `balanced` 候选，把两条配对命令都加上
`--adaptive-preset balanced`，并把输出放入独立目录（例如 `reports/balanced/`）；该参数对 upstream 不生效，只用于固定配对实验标签。分析脚本会拒绝把不同策略档位混入同一份汇总。必须完成同机、同 trace、同 seed 的新配对后，才能评价该档位。

## 讲解抓手

- prefill 处理整段 prompt，单次计算量大；decode 通常每个活跃请求每步生成一个 token。
- 上游当前每步只能选择一个阶段。连续长 prefill 会暂停 decode，抬高 ITL；严格 decode 优先又可能让新请求 TTFT 变差。
- 本项目的取舍是：限制连续 prefill 步数、切分长 prefill、优先短剩余请求，同时用 aging 给长请求确定的进展机会。
- 实测表明短请求首 token 显著提前，但长请求首 token 明显推迟；这是可配置策略的服务等级取舍，不是所有指标同时变好。
- 单元测试只能证明状态和公平性边界，GPU 对照才用于性能结论。

更完整说明见 [架构与算法边界](docs/architecture.md) 与 [实现进度与限制](docs/progress.md)。
本机实际执行结果见 [本地测试与实测记录](docs/test-results.md)。
云 GPU 选型、分阶段费用和强制停止条件见 [云 GPU 预算](docs/gpu-budget.md)。
