from __future__ import annotations

import atexit
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .integration import replace_scheduler
from .policy import policy_for_preset


SCHEDULER_POLICIES = ("upstream", "latency", "balanced")


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    scheduler_policy: str
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    mean_itl_ms: float | None
    elapsed_ms: float
    peak_kv_blocks: int

    def to_dict(self) -> dict[str, object]:
        return {
            "scheduler_policy": self.scheduler_policy,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "ttft_ms": self.ttft_ms,
            "mean_itl_ms": self.mean_itl_ms,
            "elapsed_ms": self.elapsed_ms,
            "peak_kv_blocks": self.peak_kv_blocks,
        }


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    text: str
    runtime: RuntimeMetrics

    def to_dict(self) -> dict[str, object]:
        return {"text": self.text, "runtime": self.runtime.to_dict()}


class NanoVllmRuntime:
    """Serial, observable access to one Nano-vLLM engine.

    The HTTP layer holds a process-wide lock around this runtime. Scheduler
    changes are allowed only while the engine is idle and the shared KV block
    manager has released every block.
    """

    def __init__(
        self,
        *,
        engine: Any,
        model: str,
        max_num_batched_tokens: int,
        sampling_params_factory: Callable[..., Any],
        synchronize: Callable[[], None],
        scheduler_replacer: Callable[[Any, Any], Any] = replace_scheduler,
    ) -> None:
        self.engine = engine
        self.model = model
        self.max_num_batched_tokens = max_num_batched_tokens
        self._sampling_params_factory = sampling_params_factory
        self._synchronize = synchronize
        self._scheduler_replacer = scheduler_replacer
        self._upstream_scheduler = engine.scheduler
        self._active_policy = "upstream"
        self._closed = False

    @classmethod
    def load(
        cls,
        *,
        model: str,
        max_model_len: int = 4096,
        max_num_batched_tokens: int = 2048,
        max_num_seqs: int = 128,
        enforce_eager: bool = True,
    ) -> "NanoVllmRuntime":  # pragma: no cover - requires a CUDA host
        import torch
        from nanovllm import LLM, SamplingParams

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; Nano-vLLM service requires an NVIDIA GPU")
        engine = LLM(
            model,
            enforce_eager=enforce_eager,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
        )
        return cls(
            engine=engine,
            model=model,
            max_num_batched_tokens=max_num_batched_tokens,
            sampling_params_factory=SamplingParams,
            synchronize=torch.cuda.synchronize,
        )

    def generate_batch(
        self,
        *,
        model: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        scheduler_policy: str,
    ) -> list[GenerationOutput]:
        self._validate_request(
            model=model,
            prompts=prompts,
            max_tokens=max_tokens,
            temperature=temperature,
            scheduler_policy=scheduler_policy,
        )
        self._activate_scheduler(scheduler_policy)

        states: dict[int, dict[str, Any]] = {}
        for prompt in prompts:
            prompt_token_ids = self.engine.tokenizer.encode(prompt)
            params = self._sampling_params_factory(
                temperature=temperature,
                max_tokens=max_tokens,
            )
            submitted_ns = time.perf_counter_ns()
            self.engine.add_request(prompt_token_ids, params)
            sequence = self.engine.scheduler.waiting[-1]
            states[sequence.seq_id] = {
                "sequence": sequence,
                "prompt_tokens": len(prompt_token_ids),
                "submitted_ns": submitted_ns,
                "token_ns": [],
                "last_completion_tokens": 0,
            }

        peak_kv_blocks = 0
        while not self.engine.is_finished():
            self.engine.step()
            received_ns = time.perf_counter_ns()
            for state in states.values():
                sequence = state["sequence"]
                current = sequence.num_completion_tokens
                previous = state["last_completion_tokens"]
                if current > previous:
                    state["token_ns"].extend([received_ns] * (current - previous))
                    state["last_completion_tokens"] = current
            peak_kv_blocks = max(peak_kv_blocks, self._used_block_count())

        self._synchronize()
        finished_ns = time.perf_counter_ns()
        if self._used_block_count() != 0:
            raise RuntimeError("Nano-vLLM leaked KV blocks after generation")

        outputs: list[GenerationOutput] = []
        for state in states.values():
            token_ns: list[int] = state["token_ns"]
            submitted_ns = state["submitted_ns"]
            sequence = state["sequence"]
            first_ns = token_ns[0] if token_ns else finished_ns
            last_ns = token_ns[-1] if token_ns else finished_ns
            intervals_ms = [
                (right - left) / 1e6
                for left, right in zip(token_ns, token_ns[1:])
            ]
            outputs.append(
                GenerationOutput(
                    text=self.engine.tokenizer.decode(sequence.completion_token_ids),
                    runtime=RuntimeMetrics(
                        scheduler_policy=scheduler_policy,
                        prompt_tokens=state["prompt_tokens"],
                        output_tokens=len(sequence.completion_token_ids),
                        ttft_ms=(first_ns - submitted_ns) / 1e6,
                        mean_itl_ms=(
                            statistics.fmean(intervals_ms) if intervals_ms else None
                        ),
                        elapsed_ms=(last_ns - submitted_ns) / 1e6,
                        peak_kv_blocks=peak_kv_blocks,
                    ),
                )
            )
        return outputs

    def close(self) -> None:
        if self._closed:
            return
        exit_method = getattr(self.engine, "exit", None)
        if callable(exit_method):
            # Nano-vLLM registers this same bound method with atexit. Remove it
            # before an explicit graceful shutdown so model workers are not
            # closed twice when the process subsequently exits.
            atexit.unregister(exit_method)
            exit_method()
        self._closed = True

    def _activate_scheduler(self, scheduler_policy: str) -> None:
        if scheduler_policy == self._active_policy:
            self._assert_idle()
            return
        self._assert_idle()
        if scheduler_policy == "upstream":
            self.engine.scheduler = self._upstream_scheduler
        else:
            policy = policy_for_preset(
                scheduler_policy,
                max_num_batched_tokens=self.max_num_batched_tokens,
            )
            self._scheduler_replacer(self.engine, policy)
        self._active_policy = scheduler_policy

    def _assert_idle(self) -> None:
        scheduler = self.engine.scheduler
        if scheduler.waiting or scheduler.running:
            raise RuntimeError("cannot switch scheduler while requests are active")
        if self._used_block_count() != 0:
            raise RuntimeError("cannot switch scheduler while KV blocks are allocated")

    def _used_block_count(self) -> int:
        return len(self.engine.scheduler.block_manager.used_block_ids)

    def _validate_request(
        self,
        *,
        model: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        scheduler_policy: str,
    ) -> None:
        if Path(model).as_posix().rstrip("/") != Path(self.model).as_posix().rstrip("/"):
            raise ValueError(f"service loaded model {self.model!r}, not {model!r}")
        if not prompts or len(prompts) > 100:
            raise ValueError("prompts must contain 1 to 100 items")
        if any(not prompt or len(prompt) > 32768 for prompt in prompts):
            raise ValueError("each prompt must contain 1 to 32768 characters")
        if not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 1 and 4096")
        if not 1.0e-10 < temperature <= 2.0:
            raise ValueError("temperature must be greater than 1e-10 and at most 2")
        if scheduler_policy not in SCHEDULER_POLICIES:
            raise ValueError(f"unsupported scheduler_policy: {scheduler_policy}")
