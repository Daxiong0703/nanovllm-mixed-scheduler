from __future__ import annotations

from dataclasses import asdict, dataclass


POLICY_PRESETS = ("latency", "balanced")


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """Knobs that are independent from Nano-vLLM's model configuration.

    The current upstream model runner executes either a prefill batch or a
    decode batch in one step.  This policy therefore mixes phases across
    consecutive steps; it does not pretend that the runner supports a
    heterogeneous batch.
    """

    prefill_chunk_tokens: int = 512
    max_consecutive_prefill_steps: int = 1
    short_request_tokens: int = 512
    aging_tokens_per_step: int = 64
    retain_events: int = 10_000

    def __post_init__(self) -> None:
        if self.prefill_chunk_tokens <= 0:
            raise ValueError("prefill_chunk_tokens must be positive")
        if self.max_consecutive_prefill_steps < 0:
            raise ValueError("max_consecutive_prefill_steps cannot be negative")
        if self.short_request_tokens <= 0:
            raise ValueError("short_request_tokens must be positive")
        if self.aging_tokens_per_step < 0:
            raise ValueError("aging_tokens_per_step cannot be negative")
        if self.retain_events < 0:
            raise ValueError("retain_events cannot be negative")


def policy_for_preset(
    name: str,
    *,
    max_num_batched_tokens: int | None = None,
) -> PolicyConfig:
    """Return a named, reviewable policy configuration.

    ``latency`` is the configuration used by the recorded RTX 4090 runs.
    ``balanced`` is an unbenchmarked candidate that promotes aged long
    requests sooner while keeping the same phase and chunking boundaries.
    """

    if name not in POLICY_PRESETS:
        choices = ", ".join(POLICY_PRESETS)
        raise ValueError(f"unknown policy preset {name!r}; expected one of: {choices}")
    chunk_tokens = 512
    if max_num_batched_tokens is not None:
        if max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        chunk_tokens = min(chunk_tokens, max_num_batched_tokens)
    aging_tokens = 64 if name == "latency" else 256
    return PolicyConfig(
        prefill_chunk_tokens=chunk_tokens,
        max_consecutive_prefill_steps=1,
        short_request_tokens=512,
        aging_tokens_per_step=aging_tokens,
    )


@dataclass(frozen=True, slots=True)
class ScheduleEvent:
    step: int
    phase: str
    sequence_ids: tuple[int, ...]
    scheduled_tokens: int
    waiting: int
    running: int
    free_blocks: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
