from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


FORMAL_REPORT = re.compile(r"gpu-(upstream|adaptive)-seed(\d+)-run(\d+)\.json$")
KNOWN_ADAPTIVE_PRESETS = {"latency", "balanced"}
SUMMARY_METRICS = {
    "throughput_tokens_per_s": "output_tokens_per_s",
    "elapsed_s": "elapsed_s",
    "ttft_ms_p50": "ttft_ms_p50",
    "ttft_ms_p95": "ttft_ms_p95",
    "itl_ms_p50": "itl_ms_p50",
    "itl_ms_p95": "itl_ms_p95",
    "peak_torch_allocated_bytes": "peak_torch_allocated_bytes",
    "peak_kv_blocks": "peak_kv_blocks",
}


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty list")
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * q)]


def percent_change(baseline: float, candidate: float) -> float:
    if baseline == 0:
        raise ValueError("cannot calculate percentage change from zero")
    return (candidate / baseline - 1.0) * 100.0


def adaptive_preset(report: dict[str, Any]) -> str:
    # Reports captured before named presets were added used the exact latency
    # configuration, so the backward-compatible label is deterministic.
    preset = str(report.get("configuration", {}).get("adaptive_preset", "latency"))
    if preset not in KNOWN_ADAPTIVE_PRESETS:
        raise ValueError(f"unknown adaptive preset in report: {preset!r}")
    return preset


def request_class_metrics(report: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in report["requests"]:
        grouped.setdefault(str(row["class"]), []).append(row)

    result: dict[str, dict[str, float | int]] = {}
    for request_class, rows in sorted(grouped.items()):
        ttft = [float(row["ttft_ms"]) for row in rows]
        request_mean_itl = [
            float(row["mean_itl_ms"])
            for row in rows
            if row["mean_itl_ms"] is not None
        ]
        result[request_class] = {
            "requests": len(rows),
            "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
            "output_tokens": sum(int(row["output_tokens"]) for row in rows),
            "ttft_ms_mean": statistics.fmean(ttft),
            "ttft_ms_p50": percentile(ttft, 0.50),
            "ttft_ms_p95": percentile(ttft, 0.95),
            # The benchmark stores one mean ITL per request, not every token
            # interval. Keep the name explicit so this is not confused with
            # the token-level ITL percentiles in the report summary.
            "request_mean_itl_ms_mean": statistics.fmean(request_mean_itl),
            "request_mean_itl_ms_p50": percentile(request_mean_itl, 0.50),
            "request_mean_itl_ms_p95": percentile(request_mean_itl, 0.95),
        }
    return result


def validate_pair(upstream: dict[str, Any], adaptive: dict[str, Any]) -> None:
    adaptive_preset(adaptive)
    for key in ("upstream_commit", "gpu", "torch", "model"):
        if upstream[key] != adaptive[key]:
            raise ValueError(f"pair mismatch for {key}: {upstream[key]!r} != {adaptive[key]!r}")

    # The adaptive preset has no effect on the upstream baseline, so it is
    # intentionally excluded from the shared-workload equality check.
    ignored_configuration = {"scheduler", "adaptive_preset", "output"}
    upstream_config = {
        key: value
        for key, value in upstream["configuration"].items()
        if key not in ignored_configuration
    }
    adaptive_config = {
        key: value
        for key, value in adaptive["configuration"].items()
        if key not in ignored_configuration
    }
    if upstream_config != adaptive_config:
        raise ValueError("paired reports do not use the same benchmark configuration")

    upstream_rows = {row["request_id"]: row for row in upstream["requests"]}
    adaptive_rows = {row["request_id"]: row for row in adaptive["requests"]}
    if upstream_rows.keys() != adaptive_rows.keys():
        raise ValueError("paired reports contain different request IDs")
    for request_id in upstream_rows:
        left = upstream_rows[request_id]
        right = adaptive_rows[request_id]
        for key in ("class", "prompt_tokens", "output_tokens"):
            if left[key] != right[key]:
                raise ValueError(f"request {request_id} mismatch for {key}")


def load_pairs(input_dir: Path) -> list[dict[str, Any]]:
    indexed: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for path in sorted(input_dir.glob("gpu-*-seed*-run*.json")):
        match = FORMAL_REPORT.fullmatch(path.name)
        if not match:
            continue
        scheduler, seed_text, run_text = match.groups()
        key = (int(seed_text), int(run_text))
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["scheduler"] != scheduler:
            raise ValueError(f"filename/content scheduler mismatch in {path}")
        indexed.setdefault(key, {})[scheduler] = report

    pairs = []
    for (seed, run), reports in sorted(indexed.items(), key=lambda item: item[0][1]):
        if set(reports) != {"upstream", "adaptive"}:
            raise ValueError(f"seed {seed} run {run} is missing a paired report")
        upstream = reports["upstream"]
        adaptive = reports["adaptive"]
        validate_pair(upstream, adaptive)
        pairs.append(
            {
                "seed": seed,
                "run": run,
                "upstream": upstream,
                "adaptive": adaptive,
            }
        )
    if not pairs:
        raise ValueError(f"no formal paired reports found under {input_dir}")
    presets = {adaptive_preset(pair["adaptive"]) for pair in pairs}
    if len(presets) != 1:
        raise ValueError(
            "cannot aggregate different adaptive presets: "
            + ", ".join(sorted(presets))
        )
    return pairs


def aggregate_values(rows: list[tuple[float, float]]) -> dict[str, Any]:
    upstream = [row[0] for row in rows]
    adaptive = [row[1] for row in rows]
    changes = [percent_change(left, right) for left, right in rows]
    return {
        "upstream_mean": statistics.fmean(upstream),
        "adaptive_mean": statistics.fmean(adaptive),
        "paired_changes_percent": changes,
        "paired_mean_change_percent": statistics.fmean(changes),
        "paired_median_change_percent": statistics.median(changes),
    }


def analyze(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    pair_rows = []
    for pair in pairs:
        upstream = pair["upstream"]
        adaptive = pair["adaptive"]
        upstream_classes = request_class_metrics(upstream)
        adaptive_classes = request_class_metrics(adaptive)
        if upstream_classes.keys() != adaptive_classes.keys():
            raise ValueError("paired reports contain different request classes")

        summary = {}
        for output_name, source_name in SUMMARY_METRICS.items():
            left = float(upstream["summary"][source_name])
            right = float(adaptive["summary"][source_name])
            summary[output_name] = {
                "upstream": left,
                "adaptive": right,
                "change_percent": percent_change(left, right),
            }
        pair_rows.append(
            {
                "seed": pair["seed"],
                "run": pair["run"],
                "requests": int(upstream["summary"]["requests"]),
                "output_tokens": int(upstream["summary"]["output_tokens"]),
                "summary": summary,
                "classes": {
                    request_class: {
                        "upstream": upstream_classes[request_class],
                        "adaptive": adaptive_classes[request_class],
                    }
                    for request_class in upstream_classes
                },
            }
        )

    aggregate_summary = {}
    for metric in SUMMARY_METRICS:
        aggregate_summary[metric] = aggregate_values(
            [
                (
                    float(row["summary"][metric]["upstream"]),
                    float(row["summary"][metric]["adaptive"]),
                )
                for row in pair_rows
            ]
        )

    class_metric_names = (
        "ttft_ms_mean",
        "ttft_ms_p50",
        "ttft_ms_p95",
        "request_mean_itl_ms_mean",
        "request_mean_itl_ms_p50",
        "request_mean_itl_ms_p95",
    )
    aggregate_classes: dict[str, dict[str, Any]] = {}
    for request_class in pair_rows[0]["classes"]:
        aggregate_classes[request_class] = {}
        for metric in class_metric_names:
            aggregate_classes[request_class][metric] = aggregate_values(
                [
                    (
                        float(row["classes"][request_class]["upstream"][metric]),
                        float(row["classes"][request_class]["adaptive"][metric]),
                    )
                    for row in pair_rows
                ]
            )

    first = pairs[0]["upstream"]
    return {
        "schema_version": 1,
        "source": "paired raw JSON reports produced by scripts/benchmark_gpu.py",
        "environment": {
            "gpu": first["gpu"],
            "torch": first["torch"],
            "model": first["model"],
            "upstream_commit": first["upstream_commit"],
            "adaptive_preset": adaptive_preset(pairs[0]["adaptive"]),
        },
        "pair_count": len(pair_rows),
        "pairs": pair_rows,
        "aggregate": {
            "summary": aggregate_summary,
            "classes": aggregate_classes,
        },
        "limitations": [
            "Three paired runs are enough to check direction, not statistical significance.",
            "The workload is synthetic and all requests are submitted before inference starts.",
            "Class-level ITL metrics summarize per-request mean ITL because raw per-token intervals were not persisted.",
            "Results apply only to the recorded model, GPU, software versions, and benchmark configuration.",
        ],
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# GPU 配对对照分析",
        "",
        f"原始数据：{result['pair_count']} 组 upstream/adaptive 配对运行。",
        f"自适应策略档位：`{result['environment']['adaptive_preset']}`。",
        "",
        "## 整体指标",
        "",
        "| 指标 | Upstream 均值 | Adaptive 均值 | 配对平均变化 | 配对中位变化 |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "throughput_tokens_per_s": "输出吞吐 (token/s)",
        "elapsed_s": "墙钟时间 (s)",
        "ttft_ms_p50": "TTFT p50 (ms)",
        "ttft_ms_p95": "TTFT p95 (ms)",
        "itl_ms_p50": "token 级 ITL p50 (ms)",
        "itl_ms_p95": "token 级 ITL p95 (ms)",
        "peak_torch_allocated_bytes": "PyTorch 峰值分配 (bytes)",
        "peak_kv_blocks": "KV block 峰值",
    }
    for metric, values in result["aggregate"]["summary"].items():
        lines.append(
            f"| {labels[metric]} | {values['upstream_mean']:.3f} | "
            f"{values['adaptive_mean']:.3f} | "
            f"{values['paired_mean_change_percent']:+.2f}% | "
            f"{values['paired_median_change_percent']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 长短请求拆分",
            "",
            "| 类别 | 指标 | Upstream 均值 | Adaptive 均值 | 配对平均变化 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    class_labels = {
        "ttft_ms_mean": "TTFT mean (ms)",
        "ttft_ms_p50": "TTFT p50 (ms)",
        "ttft_ms_p95": "TTFT p95 (ms)",
        "request_mean_itl_ms_mean": "请求平均 ITL 的 mean (ms)",
        "request_mean_itl_ms_p50": "请求平均 ITL 的 p50 (ms)",
        "request_mean_itl_ms_p95": "请求平均 ITL 的 p95 (ms)",
    }
    for request_class, metrics in result["aggregate"]["classes"].items():
        for metric, values in metrics.items():
            lines.append(
                f"| {request_class} | {class_labels[metric]} | "
                f"{values['upstream_mean']:.3f} | {values['adaptive_mean']:.3f} | "
                f"{values['paired_mean_change_percent']:+.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 正负号表示 adaptive 相对 upstream 的变化；延迟、时间、显存和 KV block 越低越好，吞吐越高越好。",
            "- 整体 ITL 是所有 token 间隔的分位数；类别级 ITL 是每请求平均 ITL 的分布，两者不可直接等同。",
            "- 三组运行用于确认方向，不足以声称统计显著性。",
            "- 请求为一次性同时提交的合成混合负载，结论不外推到在线到达过程或其他模型/GPU。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze paired Nano-vLLM GPU reports")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args()

    result = analyze(load_pairs(args.input_dir))
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
