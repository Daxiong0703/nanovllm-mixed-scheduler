# RTX 4090 云端原始产物

本目录来自用户在优云智算实例上生成并下载的 `nanovllm-gpu-reports.zip`，于 2026-11-16 原样解压到工程中。`reports/` 包含：

下载包 SHA-256：`0BB145B735761DA5876B508CB45005B79C7F269A7BDC2DD878DF3B3F0BE447BE`。

- 三组 upstream/adaptive 正式配对 JSON（seed 7、17、27）；
- 两个冷启动冒烟 JSON；
- 云端环境探测结果；
- `pip freeze` 完整依赖快照；
- 随上传包附带的 CPU 控制面报告。

正式运行共同配置：Qwen3-0.6B、100 个一次性提交的合成长短混合请求、5 个非计时预热请求、`max_model_len=2048`、`max_num_batched_tokens=2048`、`max_num_seqs=128`。每个 seed 的两种策略请求定义和输出 token 数均通过分析脚本逐请求校验。

不要手工修改这里的原始 JSON。派生结果由 `scripts/analyze_gpu_results.py` 写入 `reports/gpu-comparison.json` 和 `docs/gpu-comparison.md`。
