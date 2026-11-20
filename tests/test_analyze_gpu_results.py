from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

from analyze_gpu_results import adaptive_preset, load_pairs


def make_report(scheduler: str, preset: str | None) -> dict[str, object]:
    configuration: dict[str, object] = {
        "scheduler": scheduler,
        "seed": 7,
        "requests": 1,
        "output": "ignored.json",
    }
    if preset is not None:
        configuration["adaptive_preset"] = preset
    return {
        "scheduler": scheduler,
        "upstream_commit": "commit",
        "gpu": "gpu",
        "torch": "torch",
        "model": "model",
        "configuration": configuration,
        "requests": [
            {
                "request_id": "req-0000",
                "class": "short",
                "prompt_tokens": 32,
                "output_tokens": 8,
            }
        ],
    }


class AnalyzeGpuResultsTests(unittest.TestCase):
    def test_legacy_adaptive_report_is_labeled_latency(self) -> None:
        self.assertEqual("latency", adaptive_preset(make_report("adaptive", None)))

    def test_mixed_adaptive_presets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, run, preset in ((7, 1, "latency"), (17, 2, "balanced")):
                upstream = make_report("upstream", preset)
                adaptive = make_report("adaptive", preset)
                upstream["configuration"]["seed"] = seed
                adaptive["configuration"]["seed"] = seed
                (root / f"gpu-upstream-seed{seed}-run{run}.json").write_text(
                    json.dumps(upstream),
                    encoding="utf-8",
                )
                (root / f"gpu-adaptive-seed{seed}-run{run}.json").write_text(
                    json.dumps(adaptive),
                    encoding="utf-8",
                )

            with self.assertRaisesRegex(ValueError, "different adaptive presets"):
                load_pairs(root)


if __name__ == "__main__":
    unittest.main()
