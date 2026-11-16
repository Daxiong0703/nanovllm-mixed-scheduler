# 本地测试与实测记录

日期：2026-11-16。机器与依赖的机器可读记录见 `reports/environment.json`。

## 正确性测试

命令：

```powershell
python -m unittest discover -s tests -v
```

结果：6/6 通过。覆盖短请求绕过长请求、decode 进度上界、老化防饥饿、不可分配大请求不阻塞小请求、完成后 KV blocks 全部释放，以及对空闲 Nano-vLLM 引擎的安全调度器替换。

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

尚无。原因是本机没有 NVIDIA GPU、CUDA 或可运行的 Nano-vLLM GPU 依赖。`scripts/benchmark_gpu.py` 已提供逐请求 TTFT、ITL、吞吐、CUDA Event 和 KV block/显存采集入口；只有云 GPU 实际运行后才更新本节。
