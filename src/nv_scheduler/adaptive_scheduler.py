from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from .policy import PolicyConfig, ScheduleEvent


@dataclass(slots=True)
class _RequestMeta:
    enqueue_step: int
    enqueue_order: int


class AdaptivePhaseScheduler:
    """Drop-in scheduler for Nano-vLLM commit bb823b3.

    Compared with the upstream prefill-first scheduler, this implementation:

    * bounds the number of consecutive prefill steps while decode is runnable;
    * chunks prefill work so one long prompt cannot occupy an unbounded run;
    * selects short remaining prefills first, with aging to prevent starvation;
    * skips a temporarily unallocatable head request instead of blocking every
      request behind it;
    * records bounded, JSON-serializable decision events.

    It intentionally preserves the upstream `(seqs, is_prefill)` interface.
    """

    def __init__(
        self,
        config: Any,
        policy: PolicyConfig | None = None,
        block_manager: Any | None = None,
    ) -> None:
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.policy = policy or PolicyConfig()
        if block_manager is None:
            try:
                from nanovllm.engine.block_manager import BlockManager
            except ImportError as exc:  # pragma: no cover - exercised on GPU host
                raise RuntimeError(
                    "Nano-vLLM is not installed; pass a block_manager for CPU tests"
                ) from exc
            block_manager = BlockManager(
                config.num_kvcache_blocks, config.kvcache_block_size
            )
        self.block_manager = block_manager
        self.waiting: deque[Any] = deque()
        self.running: deque[Any] = deque()
        self.events: deque[ScheduleEvent] = deque(maxlen=self.policy.retain_events or None)
        self.step_index = 0
        self._enqueue_order = 0
        self._meta: dict[int, _RequestMeta] = {}
        self._consecutive_prefill_steps = 0

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Any) -> None:
        self.waiting.append(seq)
        self._meta[id(seq)] = _RequestMeta(self.step_index, self._enqueue_order)
        self._enqueue_order += 1

    def schedule(self) -> tuple[list[Any], bool]:
        if self.is_finished():
            raise RuntimeError("schedule() called with no pending sequences")
        self.step_index += 1

        decode_due = bool(self.running) and (
            not self.waiting
            or self._consecutive_prefill_steps
            >= self.policy.max_consecutive_prefill_steps
        )
        if decode_due:
            decoded = self._schedule_decode()
            if decoded:
                self._consecutive_prefill_steps = 0
                self._record(decoded, is_prefill=False)
                return decoded, False

        prefills = self._schedule_prefill()
        if prefills:
            self._consecutive_prefill_steps += 1
            self._record(prefills, is_prefill=True)
            return prefills, True

        decoded = self._schedule_decode()
        if decoded:
            self._consecutive_prefill_steps = 0
            self._record(decoded, is_prefill=False)
            return decoded, False

        raise RuntimeError(
            "no request can be scheduled: the head-of-line request may exceed "
            "the total KV-cache capacity"
        )

    def _schedule_prefill(self) -> list[Any]:
        scheduled: list[Any] = []
        admitted: set[int] = set()
        num_batched_tokens = 0

        # Rank once per step. Re-scanning the whole deque for every admitted
        # request made the first implementation quadratic in the queue length.
        for seq in self._ordered_waiting():
            if len(scheduled) >= self.max_num_seqs:
                break
            remaining_budget = self.max_num_batched_tokens - num_batched_tokens
            if remaining_budget <= 0:
                break

            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    continue
                remaining_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_cached_blocks = 0
                remaining_tokens = seq.num_tokens - seq.num_cached_tokens

            if remaining_tokens <= 0:
                raise RuntimeError(f"sequence {seq.seq_id} has invalid prefill state")

            chunk = min(
                remaining_tokens,
                remaining_budget,
                self.policy.prefill_chunk_tokens,
            )
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = chunk
            num_batched_tokens += chunk

            if seq.num_cached_tokens + chunk == seq.num_tokens:
                seq.status = self._status(seq, "RUNNING")
                admitted.add(id(seq))
                self.running.append(seq)
            scheduled.append(seq)

        if admitted:
            self.waiting = deque(seq for seq in self.waiting if id(seq) not in admitted)

        return scheduled

    def _ordered_waiting(self) -> list[Any]:
        def priority(seq: Any) -> tuple[int, int, int, int]:
            meta = self._meta[id(seq)]
            cached = seq.num_cached_tokens
            remaining = max(0, seq.num_tokens - cached)
            age = max(0, self.step_index - meta.enqueue_step)
            aged_remaining = remaining - self.policy.aging_tokens_per_step * age
            short_lane = 0 if remaining <= self.policy.short_request_tokens else 1
            return (short_lane, aged_remaining, meta.enqueue_order, seq.seq_id)

        # Once aging has driven a long request to zero or below, let it compete
        # in the short lane. This is the starvation-prevention boundary.
        def fair_priority(seq: Any) -> tuple[int, int, int, int]:
            lane, score, order, seq_id = priority(seq)
            if score <= 0:
                lane = 0
            return (lane, score, order, seq_id)

        return sorted(self.waiting, key=fair_priority)

    def _schedule_decode(self) -> list[Any]:
        scheduled: list[Any] = []
        while self.running and len(scheduled) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled.append(seq)
        self.running.extendleft(reversed(scheduled))
        return scheduled

    def preempt(self, seq: Any) -> None:
        seq.status = self._status(seq, "WAITING")
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        self._meta.setdefault(
            id(seq), _RequestMeta(self.step_index, self._enqueue_order)
        )

    def postprocess(
        self,
        seqs: list[Any],
        token_ids: list[int],
        is_prefill: bool,
    ) -> None:
        for seq, token_id in zip(seqs, token_ids, strict=True):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (
                (not seq.ignore_eos and token_id == self.eos)
                or seq.num_completion_tokens == seq.max_tokens
            ):
                seq.status = self._status(seq, "FINISHED")
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                self._meta.pop(id(seq), None)

    def _record(self, seqs: list[Any], is_prefill: bool) -> None:
        if self.policy.retain_events == 0:
            return
        free = getattr(self.block_manager, "free_block_ids", None)
        free_count = len(free) if free is not None else None
        self.events.append(
            ScheduleEvent(
                step=self.step_index,
                phase="prefill" if is_prefill else "decode",
                sequence_ids=tuple(seq.seq_id for seq in seqs),
                scheduled_tokens=sum(seq.num_scheduled_tokens for seq in seqs),
                waiting=len(self.waiting),
                running=len(self.running),
                free_blocks=free_count,
            )
        )

    @staticmethod
    def _status(seq: Any, name: str) -> Any:
        try:
            return getattr(type(seq.status), name)
        except AttributeError as exc:
            raise TypeError("sequence.status must be an enum with WAITING/RUNNING/FINISHED") from exc
