from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count


class SyntheticStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass(slots=True)
class SyntheticConfig:
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 512
    eos: int = -1
    kvcache_block_size: int = 16
    num_kvcache_blocks: int = 32_768


class SyntheticSequence:
    counter = count()

    def __init__(self, prompt_tokens: int, output_tokens: int, block_size: int = 16):
        if prompt_tokens <= 0 or output_tokens <= 0:
            raise ValueError("prompt_tokens and output_tokens must be positive")
        self.seq_id = next(self.counter)
        self.status = SyntheticStatus.WAITING
        self.token_ids = [1] * prompt_tokens
        self.num_tokens = prompt_tokens
        self.num_prompt_tokens = prompt_tokens
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table: list[int] = []
        self.max_tokens = output_tokens
        self.ignore_eos = True
        self.block_size = block_size

    def __len__(self) -> int:
        return self.num_tokens

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        self.num_tokens += 1


class SyntheticBlockManager:
    """Allocation-faithful KV block model without hashing or GPU tensors."""

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    def can_allocate(self, seq: SyntheticSequence) -> int:
        return 0 if len(self.free_block_ids) >= seq.num_blocks else -1

    def allocate(self, seq: SyntheticSequence, num_cached_blocks: int) -> None:
        if num_cached_blocks != 0:
            raise ValueError("synthetic manager does not model prefix-cache hits")
        for _ in range(seq.num_blocks):
            block_id = self.free_block_ids.popleft()
            self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

    def deallocate(self, seq: SyntheticSequence) -> None:
        for block_id in seq.block_table:
            self.used_block_ids.remove(block_id)
            self.free_block_ids.append(block_id)
        seq.block_table.clear()
        seq.num_cached_tokens = 0

    def can_append(self, seq: SyntheticSequence) -> bool:
        needs_block = len(seq) % self.block_size == 1
        return not needs_block or bool(self.free_block_ids)

    def may_append(self, seq: SyntheticSequence) -> None:
        if len(seq) % self.block_size == 1:
            block_id = self.free_block_ids.popleft()
            self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

    def hash_blocks(self, seq: SyntheticSequence) -> None:
        return None


def drive_to_completion(scheduler: object, max_steps: int = 100_000) -> int:
    steps = 0
    while not scheduler.is_finished():
        seqs, is_prefill = scheduler.schedule()
        scheduler.postprocess(seqs, [2] * len(seqs), is_prefill)
        steps += 1
        if steps > max_steps:
            raise RuntimeError("synthetic workload did not converge")
    return steps
