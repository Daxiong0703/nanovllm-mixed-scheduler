from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from .adaptive_scheduler import AdaptivePhaseScheduler
from .policy import PolicyConfig


def replace_scheduler(engine: Any, policy: PolicyConfig | None = None) -> AdaptivePhaseScheduler:
    """Replace an idle Nano-vLLM engine's scheduler without reallocating KV cache."""

    old = engine.scheduler
    if old.waiting or old.running:
        raise RuntimeError("scheduler replacement is only safe before requests are added")
    blocks = getattr(old.block_manager, "blocks", None)
    if blocks is None:
        raise TypeError("unsupported Nano-vLLM BlockManager: missing blocks")
    config = SimpleNamespace(
        max_num_seqs=old.max_num_seqs,
        max_num_batched_tokens=old.max_num_batched_tokens,
        eos=old.eos,
        kvcache_block_size=old.block_size,
        num_kvcache_blocks=len(blocks),
    )
    scheduler = AdaptivePhaseScheduler(
        config,
        policy=policy,
        block_manager=old.block_manager,
    )
    engine.scheduler = scheduler
    return scheduler
