"""Check cost aggregation and the timing protocol without GPU or dataset access."""

from collections import Counter
import unittest
from unittest.mock import patch

import torch

from scripts import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_rejects_mixed_hardware_and_separates_validation_cost(self):
        current = {"device": "cuda", "gpu": "synthetic GPU"}
        rows = [
            dict(method="cnn", size=1000, seed=i, environment=current.copy(),
                 train_seconds=t, validation_seconds=2, training_seconds=t + 2,
                 parameter_count=10, c4_accuracy=0.5, upright_accuracy=0.6, rotation_agreement=0.3)
            for i, t in enumerate((1, 2, 3))
        ]
        group, = benchmark.training_costs(rows, current)
        self.assertEqual(group["train_seconds_mean"], 2)
        self.assertEqual(group["training_seconds_mean"], 4)
        self.assertEqual(group["training_seconds_std"], 1)
        rows[0]["environment"]["gpu"] = "other GPU"
        with self.assertRaisesRegex(ValueError, "environment mismatch"):
            benchmark.training_costs(rows, current)

    def test_warmup_is_excluded_and_every_position_is_balanced(self):
        models = {name: torch.nn.Identity() for name in benchmark.METHODS}
        elapsed = iter(range(0, 10**10, 1_000_000))
        with patch.object(benchmark.time, "perf_counter_ns", side_effect=elapsed), \
                patch.object(benchmark.train, "_sync") as sync:
            trials, stats = benchmark.measure(models, torch.zeros(128, 1, 28, 28))
        self.assertEqual(sync.call_count, 2 * 3 * (benchmark.WARMUP + benchmark.REPEATS))
        self.assertEqual(len(trials), benchmark.REPEATS * 3)
        positions = Counter((t["method"], t["position"]) for t in trials)
        self.assertEqual(len(positions), 9)
        self.assertEqual(set(positions.values()), {benchmark.REPEATS // 3})
        for item in stats:
            self.assertEqual(item["batch_ms_median"], 1)
            self.assertEqual(item["batch_ms_q1"], 1)
            self.assertEqual(item["batch_ms_q3"], 1)
