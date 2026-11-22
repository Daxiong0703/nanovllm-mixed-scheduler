from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def main() -> None:  # pragma: no cover - launches a long-running GPU service
    parser = argparse.ArgumentParser(description="Serve Nano-vLLM batch generation")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    args = parser.parse_args()

    os.environ["NANOVLLM_MODEL"] = args.model
    os.environ["NANOVLLM_MAX_MODEL_LEN"] = str(args.max_model_len)
    os.environ["NANOVLLM_MAX_NUM_BATCHED_TOKENS"] = str(args.max_num_batched_tokens)
    os.environ["NANOVLLM_MAX_NUM_SEQS"] = str(args.max_num_seqs)

    import uvicorn

    uvicorn.run("nv_scheduler.service:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
