from __future__ import annotations

from dataclasses import asdict, dataclass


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
