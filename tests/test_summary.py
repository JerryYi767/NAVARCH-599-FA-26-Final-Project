"""Offline integrity and numeric-oracle tests for experiment summaries."""

import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import rotation_project


_SCRIPT = Path(rotation_project.__file__).resolve().parent.parent / "scripts" / "summarize.py"
_SPEC = importlib.util.spec_from_file_location("rotation_summary_under_test", _SCRIPT)
summary = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(summary)


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sample_row(method="cnn", size=1000, seed=0):
    return {
        "method": method, "size": size, "seed": seed,
        "parameter_count": 23946, "status": "complete", "epochs_completed": 30,
        "split_sha256": "one-fixed-split", "source_sha256": "one-execution-version",
        "upright_accuracy": 0.7, "c4_accuracy": 0.6,
        "rotation_agreement": 0.5, "training_seconds": 10.0,
    }


class SummaryCollectionTests(unittest.TestCase):
    def setUp(self):
        self.config = {"sizes": [1000, 5000], "seeds": [0, 1, 2], "epochs": 30,
                       "protocol_version": "synthetic-summary-test"}
        self.methods = ["cnn", "cnn_aug"]
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = []
        for method in self.methods:
            for size in self.config["sizes"]:
                for seed in self.config["seeds"]:
                    row = sample_row(method, size, seed)
                    row["config_sha256"] = config_hash(self.config)
                    path = self.root / method / f"n{size}" / f"seed{seed}" / "metrics.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(row), encoding="utf-8")
                    self.paths.append(path)

    def mutate(self, changes, index=0):
        path = self.paths[index]
        row = json.loads(path.read_text(encoding="utf-8"))
        row.update(changes)
        path.write_text(json.dumps(row), encoding="utf-8")

    def collect(self):
        return summary.collect(self.root, self.config, self.methods)

    def test_complete_matrix_has_exactly_one_row_for_every_requested_run(self):
        rows = self.collect()
        self.assertEqual(len(rows), 12)
        actual = {(row["method"], row["size"], row["seed"]) for row in rows}
        expected = {(m, n, s) for m in self.methods for n in [1000, 5000] for s in [0, 1, 2]}
        self.assertEqual(actual, expected)

    def test_missing_run_is_not_reported_as_a_complete_matrix(self):
        self.paths[4].unlink()
        with self.assertRaisesRegex(ValueError, "Missing complete run"):
            self.collect()

    def test_incomplete_status_or_epoch_budget_is_rejected(self):
        for changes in [{"status": "running"}, {"epochs_completed": 29}, {"epochs_completed": 31}]:
            with self.subTest(changes=changes):
                self.mutate({"status": "complete", "epochs_completed": 30})
                self.mutate(changes)
                with self.assertRaisesRegex(ValueError, "Incomplete run"):
                    self.collect()

    def test_path_and_record_identity_must_agree(self):
        self.mutate({"seed": 99})
        with self.assertRaisesRegex(ValueError, "Run identity mismatch"):
            self.collect()

    def test_mixed_configuration_cannot_be_summarized_together(self):
        self.mutate({"config_sha256": "different-config"}, index=11)
        with self.assertRaisesRegex(ValueError, "Configuration hash mismatch"):
            self.collect()

    def test_mixed_splits_cannot_be_summarized_together(self):
        self.mutate({"split_sha256": "other-split"}, index=11)
        with self.assertRaisesRegex(ValueError, "different data splits"):
            self.collect()

    def test_mixed_source_versions_within_a_method_are_rejected(self):
        self.mutate({"source_sha256": "changed-version"}, index=2)
        with self.assertRaisesRegex(ValueError, "mix source versions"):
            self.collect()

    def test_a_and_b_must_use_the_same_execution_code(self):
        for i in range(6, 12):
            self.mutate({"source_sha256": "other-consistent-version"}, index=i)
        with self.assertRaisesRegex(ValueError, "different shared execution code"):
            self.collect()

    def test_each_method_must_match_current_shared_pipeline_and_plugin(self):
        rows = self.collect()
        summary.validate_current_sources(rows, {"cnn": "one-execution-version", "cnn_aug": "one-execution-version"})
        with self.assertRaisesRegex(ValueError, "source differs"):
            summary.validate_current_sources(rows, {"cnn": "one-execution-version", "cnn_aug": "new-version"})

    def test_nan_infinite_negative_or_out_of_range_metrics_are_rejected(self):
        for changes in [{"c4_accuracy": float("nan")}, {"training_seconds": float("inf")},
                        {"training_seconds": -1}, {"rotation_agreement": 1.01},
                        {"upright_accuracy": "0.9"}]:
            with self.subTest(changes=changes):
                self.mutate({"c4_accuracy": 0.6, "training_seconds": 10.0,
                             "rotation_agreement": 0.5, "upright_accuracy": 0.7})
                self.mutate(changes)
                with self.assertRaises(ValueError):
                    self.collect()


class SummaryNumericOracleTests(unittest.TestCase):
    def test_markdown_values_are_under_the_correct_metric_headers(self):
        rows = [sample_row(seed=0), sample_row(seed=1), sample_row(seed=2)]
        lines = summary.markdown_table(summary.aggregate(rows))
        headers = [s.strip() for s in lines[0].strip('|').split('|')]
        values = [s.strip() for s in lines[2].strip('|').split('|')]
        cells = dict(zip(headers, values))
        self.assertEqual(cells['C4 accuracy'], '60.00 ± 0.00')
        self.assertEqual(cells['Upright accuracy'], '70.00 ± 0.00')
        self.assertEqual(cells['Rotation agreement'], '50.00 ± 0.00')

    def test_aggregate_uses_sample_standard_deviation_not_population_sd(self):
        rows = []
        for seed, accuracy, seconds in [(0, 0.2, 10.0), (1, 0.5, 20.0), (2, 0.8, 30.0)]:
            row = sample_row(seed=seed)
            row.update(upright_accuracy=accuracy, c4_accuracy=accuracy,
                       rotation_agreement=accuracy, training_seconds=seconds)
            rows.append(row)
        result = summary.aggregate(rows)[0]
        self.assertEqual(result["n_seeds"], 3)
        for name in ["upright_accuracy", "c4_accuracy", "rotation_agreement"]:
            self.assertAlmostEqual(result[name + "_mean"], 0.5)
            self.assertAlmostEqual(result[name + "_std"], 0.3)
            self.assertNotAlmostEqual(result[name + "_std"], math.sqrt(0.06))
        # Timing is kept with per-run hardware metadata, never aggregated here.
        self.assertNotIn("training_seconds_mean", result)
        self.assertNotIn("training_seconds_std", result)

    def test_aggregate_rejects_repeated_seeds_or_insufficient_replication(self):
        for rows in [[sample_row(seed=0)], [sample_row(seed=0), sample_row(seed=0)]]:
            with self.subTest(length=len(rows)):
                with self.assertRaisesRegex(ValueError, "distinct seeds"):
                    summary.aggregate(rows)

    def test_aggregate_rejects_parameter_changes_within_a_group(self):
        rows = [sample_row(seed=0), sample_row(seed=1)]
        rows[1]["parameter_count"] += 1
        with self.assertRaisesRegex(ValueError, "Parameter count changed"):
            summary.aggregate(rows)

    def test_paired_deltas_match_seed_identity_and_report_percentage_points(self):
        baseline = []
        comparison = []
        for seed, base_c4, aug_c4, base_up, aug_up in [
            (0, 0.2, 0.3, 0.5, 0.4), (1, 0.8, 0.6, 0.7, 0.8), (2, 0.5, 0.9, 0.4, 0.6)
        ]:
            base = sample_row("cnn", seed=seed)
            base.update(c4_accuracy=base_c4, upright_accuracy=base_up)
            augmented = sample_row("cnn_aug", seed=seed)
            augmented.update(c4_accuracy=aug_c4, upright_accuracy=aug_up)
            baseline.append(base)
            comparison.append(augmented)
        # Input order deliberately differs between methods; pairing by position is wrong.
        rows = [comparison[2], baseline[1], comparison[0], baseline[2], baseline[0], comparison[1]]
        deltas = summary.paired_differences(rows)
        self.assertEqual([row["seed"] for row in deltas], [0, 1, 2])
        for row, c4, upright in zip(deltas, [10.0, -20.0, 40.0], [-10.0, 10.0, 20.0]):
            self.assertAlmostEqual(row["c4_accuracy_delta_pp"], c4)
            self.assertAlmostEqual(row["upright_accuracy_delta_pp"], upright)
            self.assertEqual(row["reference"], "cnn")
            self.assertEqual(row["comparison"], "cnn_aug")

    def test_paired_difference_rejects_missing_reference_seed(self):
        with self.assertRaisesRegex(ValueError, "Missing matched seed"):
            summary.paired_differences([sample_row("cnn", seed=0), sample_row("cnn_aug", seed=1)])

    def test_classmate_can_compare_c4_against_augmentation(self):
        baseline = sample_row("cnn_aug", seed=2)
        baseline["c4_accuracy"] = 0.6
        equivariant = copy.deepcopy(baseline)
        equivariant.update(method="c4", c4_accuracy=0.7)
        result = summary.paired_differences([equivariant, baseline], "cnn_aug", "c4")[0]
        self.assertAlmostEqual(result["c4_accuracy_delta_pp"], 10.0)
        self.assertEqual(result["reference"], "cnn_aug")


if __name__ == "__main__":
    unittest.main()
