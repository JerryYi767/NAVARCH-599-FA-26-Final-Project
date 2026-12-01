"""Synthetic regression checks for atomic, non-destructive result exports."""

import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rotation_project


_SCRIPT = Path(rotation_project.__file__).resolve().parent.parent / "scripts" / "summarize.py"
_SPEC = importlib.util.spec_from_file_location("rotation_export_under_test", _SCRIPT)
exporter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(exporter)


def snapshot(directory):
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def placeholder_figures(_summary, output):
    # Exercise the export transaction, not matplotlib rendering.
    (output / "accuracy_vs_data.png").write_bytes(b"synthetic-accuracy-figure\x00\xff")
    (output / "rotation_agreement.png").write_bytes(b"synthetic-agreement-figure")


class ExportSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runs = self.root / "source-runs"
        self.output = self.root / "exports" / "result"
        self.config = {"sizes": [1000], "seeds": [0, 1, 2], "epochs": 30}
        self.methods = ["cnn", "cnn_aug"]
        config_hash = hashlib.sha256(json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.rows = []
        for method in self.methods:
            for seed in self.config["seeds"]:
                row = {
                    "method": method, "size": 1000, "seed": seed,
                    "status": "complete", "epochs_completed": 30,
                    "parameter_count": 23946, "best_epoch": 12,
                    "best_validation_c4_accuracy": 0.6,
                    "upright_accuracy": 0.7 + seed / 100,
                    "c4_accuracy": 0.6 + seed / 100,
                    "rotation_agreement": 0.5 + seed / 100,
                    "training_seconds": 12.0 + seed,
                    "train_seconds": 9.0 + seed, "validation_seconds": 3.0,
                    "checkpoint_io_seconds": 0.5, "test_seconds": 0.25,
                    "config_sha256": config_hash, "split_sha256": "fixed-split",
                    "source_sha256": "shared-source",
                    "environment": {
                        "device": "cpu" if seed == 0 else "cuda",
                        "gpu": None if seed == 0 else "Synthetic GPU",
                        "torch": "synthetic-version", "cpu_threads": seed + 1,
                        "deterministic_algorithms": True,
                    },
                }
                self.rows.append(row)
                source = self.runs / method / "n1000" / f"seed{seed}"
                source.mkdir(parents=True)
                (source / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
                (source / "config.json").write_text(json.dumps(self.config), encoding="utf-8")
                (source / "history.csv").write_bytes(b"epoch,validation_c4_accuracy\n1,0.6\n")
                (source / "best.pt").write_bytes(b"synthetic-checkpoint\x00\xff" + method.encode() + bytes([seed]))
        self.aggregated = exporter.aggregate(self.rows)

    def publish(self, archive=True):
        return exporter.publish_results(self.config, self.rows, self.aggregated,
                                        self.methods, self.runs, self.output, archive=archive)

    def test_existing_output_directory_is_preserved_byte_for_byte(self):
        self.output.mkdir(parents=True)
        (self.output / "sentinel.txt").write_bytes(b"user-owned results must survive\x00")
        (self.output / "nested").mkdir()
        (self.output / "nested" / "old.csv").write_bytes(b"old,results\n1,2\n")
        before = snapshot(self.output)
        with patch.object(exporter, "save_figures") as figures:
            with self.assertRaises(FileExistsError):
                self.publish()
            figures.assert_not_called()
        self.assertEqual(snapshot(self.output), before)
        self.assertFalse(self.output.with_name(".result.lock").exists())

    def test_existing_output_file_is_preserved(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"not an export directory")
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(self.output.read_bytes(), b"not an export directory")

    def test_missing_archive_input_fails_before_any_output_is_created(self):
        (self.runs / "cnn_aug" / "n1000" / "seed2" / "best.pt").unlink()
        before = snapshot(self.runs)
        with patch.object(exporter, "save_figures") as figures:
            with self.assertRaisesRegex(ValueError, "Missing archive artifact"):
                self.publish()
            figures.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.parent.exists())
        self.assertEqual(snapshot(self.runs), before)

    def test_figure_failure_leaves_no_partial_output_or_lock(self):
        before = snapshot(self.runs)

        def fail_after_partial_figure(_summary, destination):
            (destination / "partial.png").write_bytes(b"partial figure")
            raise RuntimeError("synthetic renderer failure")

        with patch.object(exporter, "save_figures", side_effect=fail_after_partial_figure):
            with self.assertRaisesRegex(RuntimeError, "synthetic renderer failure"):
                self.publish()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name(".result.lock").exists())
        self.assertEqual(list(self.output.parent.iterdir()), [])
        self.assertEqual(snapshot(self.runs), before)

    def test_success_copies_exact_bytes_and_manifest_covers_every_published_file(self):
        source_before = snapshot(self.runs)
        with patch.object(exporter, "save_figures", side_effect=placeholder_figures):
            self.publish()
        self.assertTrue(self.output.is_dir())
        self.assertEqual(snapshot(self.runs), source_before)
        self.assertEqual(snapshot(self.output / "runs"), source_before)
        actual = snapshot(self.output)
        manifest = json.loads(actual.pop("SHA256SUMS.json"))
        expected = {name: hashlib.sha256(content).hexdigest() for name, content in actual.items()}
        self.assertEqual(manifest, expected)
        self.assertIn("per_run.csv", manifest)
        self.assertIn("summary.csv", manifest)
        self.assertIn("paired_augmentation_differences.csv", manifest)
        self.assertIn("runs/cnn_aug/n1000/seed2/best.pt", manifest)
        self.assertFalse(self.output.with_name(".result.lock").exists())
        self.assertFalse(any(p.name.startswith(".summary-") for p in self.output.parent.iterdir()))
        before_second_export = snapshot(self.output)
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertEqual(snapshot(self.output), before_second_export)

    def test_existing_export_lock_is_not_removed_by_another_exporter(self):
        self.output.parent.mkdir(parents=True)
        lock = self.output.with_name(".result.lock")
        lock.write_bytes(b"another export owns this lock")
        with self.assertRaisesRegex(RuntimeError, "Export locked"):
            self.publish()
        self.assertFalse(self.output.exists())
        self.assertEqual(lock.read_bytes(), b"another export owns this lock")

    def test_per_run_records_retain_mixed_device_metadata_without_timing_aggregation(self):
        records = exporter.per_run_records(self.rows)
        self.assertEqual(len(records), len(self.rows))
        for original, exported in zip(self.rows, records):
            self.assertEqual(json.loads(exported["environment_json"]), original["environment"])
            self.assertEqual(exported["training_seconds"], original["training_seconds"])
            self.assertEqual(exported["seed"], original["seed"])
        self.assertEqual({json.loads(row["environment_json"])["device"] for row in records}, {"cpu", "cuda"})
        for group in self.aggregated:
            self.assertFalse(any("seconds" in key for key in group))
            self.assertIn("c4_accuracy_mean", group)
            self.assertIn("c4_accuracy_std", group)
        with patch.object(exporter, "save_figures", side_effect=placeholder_figures):
            self.publish(archive=False)
        with (self.output / "per_run.csv").open(encoding="utf-8", newline="") as stream:
            persisted = list(csv.DictReader(stream))
        for original, record in zip(self.rows, persisted):
            self.assertEqual(json.loads(record["environment_json"]), original["environment"])
            self.assertEqual(float(record["training_seconds"]), original["training_seconds"])
        self.assertFalse((self.output / "runs").exists())


if __name__ == "__main__":
    unittest.main()
