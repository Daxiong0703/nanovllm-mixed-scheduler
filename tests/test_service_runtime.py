from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from nv_scheduler.service_runtime import NanoVllmRuntime


class FakeBlockManager:
    def __init__(self) -> None:
        self.used_block_ids: set[int] = set()


class FakeScheduler:
    def __init__(self, block_manager: FakeBlockManager) -> None:
        self.waiting: list[object] = []
        self.running: list[object] = []
        self.block_manager = block_manager


class FakeTokenizer:
    def encode(self, prompt: str) -> list[int]:
        return [ord(character) for character in prompt]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


class FakeSequence:
    next_id = 0

    def __init__(self, prompt: list[int]) -> None:
        self.seq_id = FakeSequence.next_id
        FakeSequence.next_id += 1
        self.prompt = prompt
        self.completion_token_ids: list[int] = []

    @property
    def num_completion_tokens(self) -> int:
        return len(self.completion_token_ids)


class FakeEngine:
    def __init__(self) -> None:
        self.scheduler = FakeScheduler(FakeBlockManager())
        self.tokenizer = FakeTokenizer()

    def add_request(self, prompt: list[int], params: object) -> None:
        sequence = FakeSequence(prompt)
        sequence.params = params
        self.scheduler.waiting.append(sequence)
        self.scheduler.block_manager.used_block_ids.add(sequence.seq_id)

    def is_finished(self) -> bool:
        return not self.scheduler.waiting and not self.scheduler.running

    def step(self):
        sequences = list(self.scheduler.waiting)
        self.scheduler.waiting.clear()
        for sequence in sequences:
            sequence.completion_token_ids.extend([79, 75])
        self.scheduler.block_manager.used_block_ids.clear()
        return [(sequence.seq_id, sequence.completion_token_ids) for sequence in sequences], -1


class ServiceRuntimeTests(unittest.TestCase):
    def runtime(self) -> NanoVllmRuntime:
        engine = FakeEngine()

        def replace(fake_engine, policy):
            del policy
            replacement = FakeScheduler(fake_engine.scheduler.block_manager)
            fake_engine.scheduler = replacement
            return replacement

        return NanoVllmRuntime(
            engine=engine,
            model="/models/Qwen3-0.6B",
            max_num_batched_tokens=2048,
            sampling_params_factory=lambda **values: SimpleNamespace(**values),
            synchronize=lambda: None,
            scheduler_replacer=replace,
        )

    def test_batch_generation_returns_ordered_runtime_metrics(self) -> None:
        runtime = self.runtime()

        outputs = runtime.generate_batch(
            model="/models/Qwen3-0.6B",
            prompts=["short", "a longer prompt"],
            max_tokens=8,
            temperature=0.7,
            scheduler_policy="latency",
        )

        self.assertEqual(["OK", "OK"], [output.text for output in outputs])
        self.assertEqual([5, 15], [output.runtime.prompt_tokens for output in outputs])
        self.assertTrue(all(output.runtime.output_tokens == 2 for output in outputs))
        self.assertTrue(all(output.runtime.scheduler_policy == "latency" for output in outputs))
        self.assertTrue(all(output.runtime.peak_kv_blocks >= 0 for output in outputs))
        self.assertEqual(0, len(runtime.engine.scheduler.block_manager.used_block_ids))

    def test_policy_can_switch_back_to_upstream_only_while_idle(self) -> None:
        runtime = self.runtime()
        upstream = runtime.engine.scheduler
        runtime.generate_batch(
            model="/models/Qwen3-0.6B",
            prompts=["one"],
            max_tokens=2,
            temperature=1.0,
            scheduler_policy="balanced",
        )
        self.assertIsNot(upstream, runtime.engine.scheduler)
        runtime.generate_batch(
            model="/models/Qwen3-0.6B",
            prompts=["two"],
            max_tokens=2,
            temperature=1.0,
            scheduler_policy="upstream",
        )
        self.assertIs(upstream, runtime.engine.scheduler)

    def test_invalid_model_temperature_and_allocated_blocks_are_rejected(self) -> None:
        runtime = self.runtime()
        with self.assertRaisesRegex(ValueError, "loaded model"):
            runtime.generate_batch(
                model="different",
                prompts=["one"],
                max_tokens=2,
                temperature=1.0,
                scheduler_policy="upstream",
            )
        with self.assertRaisesRegex(ValueError, "temperature"):
            runtime.generate_batch(
                model="/models/Qwen3-0.6B",
                prompts=["one"],
                max_tokens=2,
                temperature=0.0,
                scheduler_policy="upstream",
            )
        runtime.engine.scheduler.block_manager.used_block_ids.add(99)
        with self.assertRaisesRegex(RuntimeError, "KV blocks"):
            runtime.generate_batch(
                model="/models/Qwen3-0.6B",
                prompts=["one"],
                max_tokens=2,
                temperature=1.0,
                scheduler_policy="latency",
            )


if __name__ == "__main__":
    unittest.main()
