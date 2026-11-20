from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from nv_scheduler.integration import replace_scheduler
from nv_scheduler.policy import POLICY_PRESETS, policy_for_preset


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * q)]


def make_workload(count: int, seed: int) -> list[dict[str, int | str]]:
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        is_long = i % 5 == 0
        rows.append(
            {
                "request_id": f"req-{i:04d}",
                "class": "long" if is_long else "short",
                "prompt_tokens": rng.randint(1024, 1536) if is_long else rng.randint(32, 96),
                "output_tokens": rng.randint(48, 64) if is_long else rng.randint(8, 16),
            }
        )
    return rows


def main() -> None:  # pragma: no cover - requires a CUDA host
    parser = argparse.ArgumentParser(description="Real Nano-vLLM GPU benchmark")
    parser.add_argument("--model", required=True)
    parser.add_argument("--scheduler", choices=("upstream", "adaptive"), required=True)
    parser.add_argument(
        "--adaptive-preset",
        choices=POLICY_PRESETS,
        default="latency",
        help=(
            "Adaptive policy preset. 'latency' reproduces the recorded RTX 4090 "
            "configuration; 'balanced' is an unbenchmarked stronger-aging candidate."
        ),
    )
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=5,
        help="Untimed requests used to initialize CUDA/Triton kernels before measurement",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from nanovllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this script must run on an NVIDIA GPU host")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    llm = LLM(
        args.model,
        enforce_eager=True,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
    )
    adaptive_policy = None
    if args.scheduler == "adaptive":
        adaptive_policy = policy_for_preset(
            args.adaptive_preset,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
        replace_scheduler(
            llm,
            adaptive_policy,
        )

    if args.warmup_requests < 0:
        raise SystemExit("--warmup-requests must be non-negative")
    if args.warmup_requests:
        warmup_workload = make_workload(args.warmup_requests, args.seed + 10_000)
        warmup_rng = random.Random(args.seed + 10_000)
        warmup_vocab_limit = min(10_000, llm.tokenizer.vocab_size - 1)
        for row in warmup_workload:
            prompt = [
                warmup_rng.randint(1, warmup_vocab_limit)
                for _ in range(int(row["prompt_tokens"]))
            ]
            params = SamplingParams(
                temperature=1.0,
                ignore_eos=True,
                max_tokens=int(row["output_tokens"]),
            )
            llm.add_request(prompt, params)
        while not llm.is_finished():
            llm.step()
        torch.cuda.synchronize()
        used_after_warmup = len(llm.scheduler.block_manager.used_block_ids)
        if used_after_warmup:
            raise RuntimeError(
                f"warmup leaked {used_after_warmup} KV blocks; refusing to measure"
            )

    workload = make_workload(args.requests, args.seed)
    request_state: dict[int, dict[str, object]] = {}
    vocab_limit = min(10_000, llm.tokenizer.vocab_size - 1)
    rng = random.Random(args.seed)
    for row in workload:
        prompt = [rng.randint(1, vocab_limit) for _ in range(int(row["prompt_tokens"]))]
        params = SamplingParams(
            temperature=1.0,
            ignore_eos=True,
            max_tokens=int(row["output_tokens"]),
        )
        submitted = time.perf_counter_ns()
        llm.add_request(prompt, params)
        seq = llm.scheduler.waiting[-1]
        request_state[seq.seq_id] = {
            **row,
            "sequence": seq,
            "submitted_ns": submitted,
            "token_ns": [],
            "last_completion_tokens": 0,
        }

    torch.cuda.reset_peak_memory_stats()
    step_events: list[tuple[torch.cuda.Event, torch.cuda.Event, str, int]] = []
    wall_start = time.perf_counter_ns()
    while not llm.is_finished():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        _, num_tokens = llm.step()
        end_event.record()
        phase = "prefill" if num_tokens > 0 else "decode"
        received = time.perf_counter_ns()
        for state in request_state.values():
            seq = state["sequence"]
            current = seq.num_completion_tokens
            previous = state["last_completion_tokens"]
            if current > previous:
                state["token_ns"].extend([received] * (current - previous))
                state["last_completion_tokens"] = current
        used_blocks = len(llm.scheduler.block_manager.used_block_ids)
        step_events.append((start_event, end_event, phase, used_blocks))
    torch.cuda.synchronize()
    wall_end = time.perf_counter_ns()

    rows = []
    all_itl_ms: list[float] = []
    for state in request_state.values():
        token_ns = state["token_ns"]
        ttft_ms = (token_ns[0] - state["submitted_ns"]) / 1e6
        itl_ms = [(b - a) / 1e6 for a, b in zip(token_ns, token_ns[1:])]
        all_itl_ms.extend(itl_ms)
        rows.append(
            {
                "request_id": state["request_id"],
                "class": state["class"],
                "prompt_tokens": state["prompt_tokens"],
                "output_tokens": len(token_ns),
                "ttft_ms": ttft_ms,
                "mean_itl_ms": statistics.fmean(itl_ms) if itl_ms else None,
                "itl_ms": itl_ms,
            }
        )

    ttfts = [float(row["ttft_ms"]) for row in rows]
    total_output = sum(int(row["output_tokens"]) for row in rows)
    elapsed_s = (wall_end - wall_start) / 1e9
    report = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "scheduler": args.scheduler,
        "upstream_commit": "bb823b3e06983d71485a8e1f23715ebd87d98ef8",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "model": args.model,
        "adaptive_policy": (
            asdict(adaptive_policy) if adaptive_policy is not None else None
        ),
        "warmup": {
            "requests": args.warmup_requests,
            "seed": args.seed + 10_000,
        },
        "configuration": vars(args) | {"output": str(args.output)},
        "summary": {
            "requests": len(rows),
            "output_tokens": total_output,
            "elapsed_s": elapsed_s,
            "output_tokens_per_s": total_output / elapsed_s,
            "ttft_ms_p50": percentile(ttfts, 0.50),
            "ttft_ms_p95": percentile(ttfts, 0.95),
            "itl_ms_p50": percentile(all_itl_ms, 0.50),
            "itl_ms_p95": percentile(all_itl_ms, 0.95),
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_kv_blocks": max(item[3] for item in step_events),
            "cuda_step_ms": {
                "prefill": [a.elapsed_time(b) for a, b, phase, _ in step_events if phase == "prefill"],
                "decode": [a.elapsed_time(b) for a, b, phase, _ in step_events if phase == "decode"],
            },
        },
        "requests": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
