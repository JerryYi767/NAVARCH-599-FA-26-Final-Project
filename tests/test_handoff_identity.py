"""Regression checks for classmate helper tracking and completed-run races."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rotation_project.config import load_config
from rotation_project import train


class HandoffIdentityTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(__file__).resolve().parent.parent / ".test_tmp"
        self.scratch.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.scratch)
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_c4_hash_tracks_recursive_helpers_without_invalidating_baselines(self):
        package = self.root / "rotation_project"
        package.mkdir()
        for name in ("config.py", "data.py", "models.py", "metrics.py", "train.py", "__main__.py", "__init__.py", "equivariant.py"):
            (package / name).write_text(f"# {name}\n", encoding="utf-8")
        helper = package / "c4_layers" / "filters.py"
        helper.parent.mkdir()
        helper.write_text("SCALE = 1\n", encoding="utf-8")
        with patch.object(train, "__file__", str(package / "train.py")):
            baseline = train.source_hash("cnn")
            self.assertEqual(baseline, train.source_hash("cnn_aug"))
            before = train.source_hash("c4")
            helper.write_text("SCALE = 2\n", encoding="utf-8")
            edited = train.source_hash("c4")
            self.assertNotEqual(before, edited)
            self.assertEqual(baseline, train.source_hash("cnn"))
            self.assertEqual(baseline, train.source_hash("cnn_aug"))
            extra = package / "c4_layers" / "pooling.py"
            extra.write_text("KERNEL = 2\n", encoding="utf-8")
            added = train.source_hash("c4")
            self.assertNotEqual(edited, added)
            self.assertEqual(baseline, train.source_hash("cnn"))
            (package / "notes.txt").write_text("documentation only", encoding="utf-8")
            self.assertEqual(added, train.source_hash("c4"))
            extra.rename(extra.with_name("spatial_pooling.py"))
            self.assertNotEqual(added, train.source_hash("c4"))
            helper.unlink()
            self.assertNotEqual(before, train.source_hash("c4"))
            self.assertEqual(baseline, train.source_hash("cnn_aug"))

    def test_completion_between_initial_check_and_lock_is_skipped(self):
        config = load_config(Path(__file__).resolve().parent.parent / "configs" / "protocol.json")
        identity = {
            "method": "cnn", "size": 1000, "seed": 0,
            "protocol_version": config["protocol_version"],
            "config_sha256": train._json_hash(config),
            "split_sha256": "split-fixture", "source_sha256": "source-fixture",
        }
        run_dir = self.root / "runs" / "cnn" / "n1000" / "seed0"
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps({"identity": identity, "protocol": config}), encoding="utf-8")
        completed = {**identity, "status": "complete", "c4_accuracy": 0.8}
        metrics_bytes = (json.dumps(completed, indent=2) + "\n").encode("utf-8")
        real_open = train.os.open

        def complete_other_run_then_acquire(path, flags, *args, **kwargs):
            if Path(path).name == ".run.lock":
                # Another process finishes after this process's first metrics check.
                (run_dir / "best.pt").write_bytes(b"completed-checkpoint-sentinel")
                (run_dir / "history.csv").write_text("epoch\n30\n", encoding="utf-8")
                (run_dir / "metrics.json").write_bytes(metrics_bytes)
            return real_open(path, flags, *args, **kwargs)

        with patch.object(train, "seed_everything"), \
                patch.object(train, "build_model", return_value=torch.nn.Linear(1, 10)), \
                patch.object(train, "prepare_splits", return_value={"split_sha256": "split-fixture"}), \
                patch.object(train, "source_hash", return_value="source-fixture"), \
                patch.object(train.os, "open", side_effect=complete_other_run_then_acquire), \
                patch.object(train, "_execute_run", return_value={"unexpected": "retraining"}) as execute:
            result = train.run_training(config, "cnn", 1000, 0, runs_dir=self.root / "runs", device="cpu", resume=True)
        execute.assert_not_called()
        self.assertEqual(result, completed)
        self.assertEqual((run_dir / "metrics.json").read_bytes(), metrics_bytes)
        self.assertEqual((run_dir / "best.pt").read_bytes(), b"completed-checkpoint-sentinel")
        self.assertFalse((run_dir / ".run.lock").exists())
        self.assertFalse((run_dir / "failure.json").exists())


if __name__ == "__main__":
    unittest.main()
