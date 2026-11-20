from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from nv_scheduler import AdaptivePhaseScheduler, PolicyConfig, policy_for_preset
from nv_scheduler.integration import replace_scheduler
from nv_scheduler.synthetic import (
    SyntheticBlockManager,
    SyntheticConfig,
    SyntheticSequence,
    SyntheticStatus,
    drive_to_completion,
)


def make_scheduler(
    *,
    max_tokens: int = 64,
    blocks: int = 4096,
    policy: PolicyConfig | None = None,
) -> AdaptivePhaseScheduler:
    config = SyntheticConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_tokens,
        num_kvcache_blocks=blocks,
    )
    manager = SyntheticBlockManager(blocks, config.kvcache_block_size)
    return AdaptivePhaseScheduler(config, policy=policy, block_manager=manager)


class AdaptiveSchedulerTests(unittest.TestCase):
    def test_named_policy_presets_are_explicit_and_distinct(self) -> None:
        latency = policy_for_preset("latency", max_num_batched_tokens=256)
        balanced = policy_for_preset("balanced", max_num_batched_tokens=256)

        self.assertEqual(256, latency.prefill_chunk_tokens)
        self.assertEqual(256, balanced.prefill_chunk_tokens)
        self.assertGreater(
            balanced.aging_tokens_per_step,
            latency.aging_tokens_per_step,
        )
        with self.assertRaisesRegex(ValueError, "unknown policy preset"):
            policy_for_preset("fastest")

    def test_balanced_preset_promotes_an_aged_long_request_sooner(self) -> None:
        def admission_step(preset: str) -> int:
            scheduler = make_scheduler(
                max_tokens=16,
                policy=policy_for_preset(preset, max_num_batched_tokens=16),
            )
            long_seq = SyntheticSequence(256, 1)
            scheduler.add(long_seq)
            for step in range(10):
                scheduler.add(SyntheticSequence(16, 1))
                seqs, is_prefill = scheduler.schedule()
                if long_seq in seqs:
                    return step
                scheduler.postprocess(seqs, [2] * len(seqs), is_prefill)
            self.fail(f"{preset} did not admit the long request")

        self.assertLess(admission_step("balanced"), admission_step("latency"))

    def test_replaces_only_an_idle_compatible_engine(self) -> None:
        config = SyntheticConfig()
        original = type("Original", (), {})()
        original.waiting = []
        original.running = []
        original.max_num_seqs = config.max_num_seqs
        original.max_num_batched_tokens = config.max_num_batched_tokens
        original.eos = config.eos
        original.block_size = config.kvcache_block_size
        original.block_manager = SyntheticBlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        # The production BlockManager exposes a concrete blocks collection.
        original.block_manager.blocks = [None] * config.num_kvcache_blocks
        engine = type("Engine", (), {"scheduler": original})()

        scheduler = replace_scheduler(engine)

        self.assertIs(engine.scheduler, scheduler)
        self.assertIs(original.block_manager, scheduler.block_manager)

    def test_short_request_bypasses_long_request(self) -> None:
        scheduler = make_scheduler()
        long_seq = SyntheticSequence(1024, 2)
        short_seq = SyntheticSequence(32, 2)
        scheduler.add(long_seq)
        scheduler.add(short_seq)

        seqs, is_prefill = scheduler.schedule()

        self.assertTrue(is_prefill)
        self.assertEqual(short_seq.seq_id, seqs[0].seq_id)

    def test_decode_progress_is_bounded_by_prefill_limit(self) -> None:
        policy = PolicyConfig(
            prefill_chunk_tokens=64,
            max_consecutive_prefill_steps=1,
            short_request_tokens=64,
            aging_tokens_per_step=16,
        )
        scheduler = make_scheduler(policy=policy)
        decoder = SyntheticSequence(16, 4)
        scheduler.add(decoder)
        seqs, phase = scheduler.schedule()
        scheduler.postprocess(seqs, [2], phase)
        self.assertEqual(1, decoder.num_completion_tokens)

        scheduler.add(SyntheticSequence(1024, 2))
        scheduler.add(SyntheticSequence(32, 2))
        seqs, phase = scheduler.schedule()

        self.assertFalse(phase)
        self.assertIn(decoder, seqs)
        scheduler.postprocess(seqs, [2] * len(seqs), phase)

        # After the bounded decode step, prefill is allowed to make progress.
        seqs, phase = scheduler.schedule()
        self.assertTrue(phase)

    def test_aging_eventually_admits_long_request(self) -> None:
        policy = PolicyConfig(
            prefill_chunk_tokens=16,
            max_consecutive_prefill_steps=10,
            short_request_tokens=16,
            aging_tokens_per_step=128,
        )
        scheduler = make_scheduler(max_tokens=16, policy=policy)
        long_seq = SyntheticSequence(256, 1)
        scheduler.add(long_seq)
        admitted_at = None

        for step in range(10):
            scheduler.add(SyntheticSequence(16, 1))
            seqs, is_prefill = scheduler.schedule()
            if long_seq in seqs:
                admitted_at = step
                break
            scheduler.postprocess(seqs, [2] * len(seqs), is_prefill)

        self.assertIsNotNone(admitted_at)

    def test_unallocatable_head_does_not_block_small_request(self) -> None:
        scheduler = make_scheduler(blocks=8)
        too_large = SyntheticSequence(1024, 1)
        fits = SyntheticSequence(16, 1)
        scheduler.add(too_large)
        scheduler.add(fits)

        seqs, is_prefill = scheduler.schedule()

        self.assertTrue(is_prefill)
        self.assertEqual([fits.seq_id], [seq.seq_id for seq in seqs])

    def test_workload_finishes_and_releases_all_blocks(self) -> None:
        scheduler = make_scheduler(
            max_tokens=128,
            policy=PolicyConfig(prefill_chunk_tokens=64),
        )
        seqs = [
            SyntheticSequence(32, 4),
            SyntheticSequence(768, 8),
            SyntheticSequence(48, 3),
        ]
        for seq in seqs:
            scheduler.add(seq)

        steps = drive_to_completion(scheduler)

        self.assertGreater(steps, 0)
        self.assertTrue(all(seq.status is SyntheticStatus.FINISHED for seq in seqs))
        self.assertEqual(0, len(scheduler.block_manager.used_block_ids))
        self.assertTrue(any(event.phase == "decode" for event in scheduler.events))


if __name__ == "__main__":
    unittest.main()
