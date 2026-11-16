# 云 GPU 选型与预算

调研日期：2026-11-16（Asia/Shanghai）。价格会随库存和活动变化，创建实例前以结算页为准。

## 结论

| 项目 | 决定 |
|---|---|
| GPU | 单卡 NVIDIA RTX 4090 24GB |
| 计费 | 按量计费，任务结束立即关机 |
| 首选平台 | 极智算；若实时库存、镜像或结算价格不合适，切换 AutoDL |
| 目标消费 | 不超过 35 元 |
| 预算上限 | 50 元；达到 45 元强制停止并复盘 |
| 存储 | 先使用平台免费盘，不主动扩容 |

## 售罄时的替代顺序

4090 是优选而不是硬要求。库存不足时按下面顺序选择，并保证 upstream 与 adaptive 的全部正式对照都在同一张卡、同一实例配置上完成：

1. **RTX 3090 24GB**：首选替代。与 4090 显存相同，属于 FlashAttention-2 官方支持的 Ampere 架构。极智算公开参考价 1.45 元/小时。
2. **RTX 4090D 24GB**：按 4090 同类处理；只有结算价不高于 2.00 元/小时时选择。
3. **RTX A5000 24GB / A10 24GB**：显存充足、Ampere 架构；只有按量价不高于 2.00 元/小时时选择。
4. **RTX A4000 16GB**：可用于 Qwen3-0.6B，但要降低 `max_num_batched_tokens`、并发和 KV Cache 压力；适合作为最后的低价备选。

不选 T4、RTX 2080 等 Turing 卡，因为当前 FlashAttention-2 CUDA 主线要求 Ampere、Ada 或 Hopper；Turing 需要另一套实现，会增加与项目目标无关的环境工作。不选 AMD 或昇腾卡，因为当前锁定的 Nano-vLLM 上游是 CUDA/NCCL 路线。

如果原平台所有合适卡都售罄，可查看其他国内按量平台。所有候选都须在登录后的控制台核对实时库存、CUDA 镜像、磁盘和最终计费规则。

来源：

- <https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support>
- <https://www.nvidia.cn/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/proviz-print-nvidia-rtx-a5000-datasheet-a4-nvidia-1609472-r8-web_zhCN.pdf>
- <https://www.yissou.com/pricing>

## 其他平台调研

当极智算和 AutoDL 库存不足时，按下面顺序检查登录后控制台。网页公开价格不是库存承诺。

| 顺序 | 平台 | 公开候选与按量价 | 选择理由 | 注意事项 |
|---:|---|---|---|---|
| 1 | 优云智算 | RTX 3090 24GB：1.19 元/时 | UCloud 旗下；文档明确提供 CUDA/PyTorch 基础镜像、按小时使用和无卡模式 | 控制台确认 CUDA 12 镜像与实时库存 |
| 2 | 矩池云 | RTX 3090 24GB：最低 1.29 元/时；RTX 4090 24GB：最低 1.54 元/时 | 按分钟计费；公开配置含 150GB/200GB 磁盘 | “最低价”可能与具体节点不同；停止并释放才结束实时计费 |
| 3 | 算家云 | RTX 3090 24GB：约 1.20 元/时；4090/4090D 公开价更低 | 国内按量平台，公开提供 3090、4090、4090D | 价格、区域和活动差异较大，必须看结算页 |
| 4 | 恒源云 | RTX 3090 24GB：约 1.71 元/时 | 有清晰的选卡文档和按量方案 | 价格高于前三项，仅作库存兜底 |

公开来源：

- 优云智算价格：<https://compshare.cn/price-list>
- 优云智算平台与镜像：<https://compshare.cn/docs/overview/platform/introduce>
- 优云智算无卡模式：<https://compshare.cn/docs/overview/announcement/update-gpu>
- 矩池云首页：<https://www.matgo.cn/>
- 矩池云计费：<https://matgo.cn/supports/reference/faqs/>
- 算家云首页：<https://suanjiayun.com/>
- 恒源云选卡文档：<https://gpushare.com/docs/getting-started/car/>

一速算的公开页面在本次调研中出现矛盾：价格页把 3090/4090 标为“有货”，首页却同时显示缺货，因此不把它作为优先推荐；只有登录控制台确认实例可创建后才使用。

按 20 GPU 小时估算：优云智算 3090 约 23.80 元，矩池云 3090 约 25.80 元，恒源云 3090 约 34.20 元，仍均在 50 元硬上限内。任何候选结算价超过 2 元/小时都先放弃，避免为小模型实验支付不必要溢价。

## 价格依据

极智算官方页面在调研时列出：

- RTX 3090 24GB：1.45 元/小时。
- RTX 4090 24GB：1.57 元/小时，15 核 CPU、60GB 内存、100GB 数据盘。
- 页面同时说明按量按秒结算、关机不收实例费用，实际库存与节点价格以控制台为准。

来源：<https://www.jygpu.com/lp/gpu-cloud-bms.html>

AutoDL 首页在调研时列出 RTX 4090 24GB 约 1.88 元/小时。其官方文档说明按量实例开机计费、关机停止 GPU 实例计费；无卡模式为 0.1 元/小时。默认数据盘 50GB，付费扩容盘约 0.0066 元/GB/日，关机后仍计存储费。

来源：

- <https://www.autodl.com/home>
- <https://api.autodl.com/docs/price/>
- <https://www.autodl.com/docs/save_money/>
- <https://api.autodl.com/docs/local_disk/>

## 为什么选择 4090

项目使用 Qwen3-0.6B。Nano-vLLM 官方仓库公开的基准环境是 RTX 4070 Laptop 8GB，因此 24GB 不是模型加载的最低要求，而是为了给 KV Cache、长短混合并发和多组参数留余量。

在极智算公开价中，4090 比同为 24GB 的 3090 每小时只多 0.12 元；即使使用 20 小时，差额也只有 2.40 元。4090 更适合缩短环境验证和重复实验时间。

来源：<https://github.com/GeeeekExplorer/nano-vllm>

## 工时与费用估算

| 阶段 | GPU 小时上限 | 按 1.57 元/时 | 按 1.88 元/时 |
|---|---:|---:|---:|
| 镜像、依赖、模型与 smoke test | 3 小时 | 4.71 元 | 5.64 元 |
| Nano-vLLM 接入与问题修复 | 5 小时 | 7.85 元 | 9.40 元 |
| upstream/adaptive 正式对照与重复 | 4 小时 | 6.28 元 | 7.52 元 |
| 参数校准、失败重跑与余量 | 4 小时 | 6.28 元 | 7.52 元 |
| 合计计划 | 16 小时 | 25.12 元 | 30.08 元 |

按 20 小时的较保守上界计算，极智算约 31.40 元，AutoDL 约 37.60 元。50 元预算可以覆盖 20 小时以上 4090 使用和少量存储/迁移余量，又不会为一次 0.6B 模型实验预留过多资金。

## 成本控制规则

1. 先按量租用，不买日包、周包或包月。
2. 实例创建后先记录 GPU 型号、驱动、CUDA、PyTorch、镜像和结算单价。
3. 环境安装超过 2 小时仍未跑通时停止计费，先分析日志，不盲目继续烧卡。
4. smoke test 未通过前不下载额外模型、不扩大上下文、不进行正式实验。
5. 正式实验采用固定 trace；每种策略先跑 1 轮校准，通过正确性检查后再跑余下 3 轮。
6. 消费达到 30 元时检查剩余任务；达到 45 元强制关机。新增消费必须重新说明原因。
7. 原始 JSON、代码和必要日志及时下载或提交；不用的付费盘立即缩容或释放。

## 不计入本轮预算

- 项目二的 Docker/Java 环境与长期服务部署。
- A100/H100、多卡、7B 以上模型或大规模生产压测。
- 为追求预设“提升百分比”而反复更换硬件或模型。

如果 4090 上的真实结果表明策略没有收益，本轮仍以负结果和适用边界结束，不追加预算制造好看的数字。
