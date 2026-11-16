from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from nv_scheduler import AdaptivePhaseScheduler, PolicyConfig
from nv_scheduler.reference_scheduler import UpstreamReferenceScheduler
from nv_scheduler.synthetic import SyntheticBlockManager, SyntheticConfig, SyntheticSequence


def percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index] / 1_000.0


def workload(requests: int) -> list[tuple[int, int]]:
    # Deterministic 4:1 short/long mix.
    result = []
    for i in range(requests):
        if i % 5 == 0:
            result.append((1024 + (i % 3) * 256, 64))
        else:
            result.append((32 + (i % 4) * 16, 16))
    return result


def run_once(kind: str, requests: int) -> dict[str, object]:
    config = SyntheticConfig(
        max_num_seqs=64,
        max_num_batched_tokens=512,
        num_kvcache_blocks=65_536,
    )
    manager = SyntheticBlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    if kind == "upstream":
        scheduler = UpstreamReferenceScheduler(config, manager)
    else:
        scheduler = AdaptivePhaseScheduler(
            config,
            policy=PolicyConfig(
                prefill_chunk_tokens=256,
                max_consecutive_prefill_steps=1,
                short_request_tokens=256,
                aging_tokens_per_step=64,
            ),
            block_manager=manager,
        )
    for prompt, output in workload(requests):
        scheduler.add(SyntheticSequence(prompt, output, config.kvcache_block_size))

    schedule_ns: list[int] = []
    postprocess_ns: list[int] = []
    steps = 0
    started = time.perf_counter_ns()
    while not scheduler.is_finished():
        before = time.perf_counter_ns()
        seqs, is_prefill = scheduler.schedule()
        after_schedule = time.perf_counter_ns()
        scheduler.postprocess(seqs, [2] * len(seqs), is_prefill)
        after_postprocess = time.perf_counter_ns()
        schedule_ns.append(after_schedule - before)
        postprocess_ns.append(after_postprocess - after_schedule)
        steps += 1
    elapsed_ns = time.perf_counter_ns() - started
    return {
        "scheduler": kind,
        "requests": requests,
        "steps": steps,
        "elapsed_ms": elapsed_ns / 1_000_000,
        "schedule_us": {
            "mean": statistics.fmean(schedule_ns) / 1_000,
            "p50": percentile(schedule_ns, 0.50),
            "p95": percentile(schedule_ns, 0.95),
            "p99": percentile(schedule_ns, 0.99),
            "max": max(schedule_ns) / 1_000,
        },
        "postprocess_us": {
            "mean": statistics.fmean(postprocess_ns) / 1_000,
            "p95": percentile(postprocess_ns, 0.95),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=250)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "reports" / "control-plane-benchmark.json",
    )
    args = parser.parse_args()
    if args.requests <= 0 or args.rounds <= 0:
        parser.error("--requests and --rounds must be positive")

    runs = []
    for round_index in range(args.rounds):
        for kind in ("upstream", "adaptive"):
            result = run_once(kind, args.requests)
            result["round"] = round_index + 1
            runs.append(result)

    report = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": "CPU control-plane scheduling only; no model or GPU inference",
        "upstream_commit": "bb823b3e06983d71485a8e1f23715ebd87d98ef8",
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "configuration": {
            "requests": args.requests,
            "rounds": args.rounds,
            "mix": "4 short requests for every 1 long request",
            "short": "prompt 32-80, output 16 tokens",
            "long": "prompt 1024-1536, output 64 tokens",
            "max_num_batched_tokens": 512,
            "max_num_seqs": 64,
        },
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
