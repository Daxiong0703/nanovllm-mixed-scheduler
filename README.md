# Nano-vLLM 长短请求混合负载调度优化

本项目针对 Nano-vLLM 在长 prompt、短 prompt 与正在 decode 的请求共同存在时的调度问题，实现一个与当前上游接口兼容的自适应分阶段调度器，并提供 CPU 正确性测试、控制面实测和真实 GPU 基准脚本。

当前状态：**核心调度代码与 CPU 测试已建立；GPU 性能结论尚未产生。** 本机没有 NVIDIA GPU/CUDA，因此仓库不会填写或暗示任何 TTFT、ITL、吞吐与显存提升数字。

## 目录

```text
src/nv_scheduler/
  adaptive_scheduler.py   核心调度器
  integration.py          替换空闲 Nano-vLLM 引擎调度器
  policy.py               策略参数与事件结构
  reference_scheduler.py  锁定上游的 CPU 对照实现
  synthetic.py            CPU 状态/KV block 测试替身
scripts/
  benchmark_control_plane.py  本机真实控制面耗时
  benchmark_gpu.py            云 GPU 端到端 TTFT/ITL/吞吐/显存
tests/
  test_adaptive_scheduler.py  正确性与进度保证
docs/
  architecture.md            架构、算法和诚实边界
  progress.md                环境、进度与待决策项
```

## 本机复现

不安装 Nano-vLLM、不需要 GPU即可运行核心测试：

```powershell
cd projects/nanovllm-mixed-scheduler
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
  --output reports/gpu-upstream-run1.json

python scripts/benchmark_gpu.py \
  --model /models/Qwen3-0.6B \
  --scheduler adaptive \
  --requests 100 \
  --output reports/gpu-adaptive-run1.json
```

脚本保存逐请求 TTFT、平均 ITL、总输出吞吐、PyTorch 峰值显存、KV block 峰值和每步 CUDA Event 时长。正式结论前至少重复三轮，并检查请求数、输出 token 数和失败情况。

## 讲解抓手

- prefill 处理整段 prompt，单次计算量大；decode 通常每个活跃请求每步生成一个 token。
- 上游当前每步只能选择一个阶段。连续长 prefill 会暂停 decode，抬高 ITL；严格 decode 优先又可能让新请求 TTFT 变差。
- 本项目的取舍是：限制连续 prefill 步数、切分长 prefill、优先短剩余请求，同时用 aging 给长请求确定的进展机会。
- 算法价值最终由同条件 GPU 对照决定；单元测试只能证明状态和公平性边界。

更完整说明见 [架构与算法边界](docs/architecture.md) 与 [实现进度与限制](docs/progress.md)。
本机实际执行结果见 [本地测试与实测记录](docs/test-results.md)。
云 GPU 选型、分阶段费用和强制停止条件见 [云 GPU 预算](docs/gpu-budget.md)。
