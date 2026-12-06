"""The actual resume, re-evaluation and summary paths must reject dependency drift."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from rotation_project import train
from rotation_project.config import load_config
from scripts import summarize


class C4EnvironmentTests(unittest.TestCase):
    def test_mismatched_dependencies_block_all_reuse(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/protocol.json")
        config.update(sizes=[1000], seeds=[0])
        versions = {"escnn": "first", "py3nj": None}
        with tempfile.TemporaryDirectory() as tmp, \
                patch("rotation_project.c4_environment.dependency_versions", return_value=versions), \
                patch.object(train, "prepare_splits", return_value={"split_sha256": "fixed"}), \
                patch.object(train, "build_model", return_value=torch.nn.Linear(1, 10)), \
                patch.object(train, "_execute_run") as execute:
            options = dict(config=config, method="c4", size=1000, seed=0, runs_dir=tmp, device="cpu")
            train.run_training(**options)
            folder = Path(tmp) / "c4/n1000/seed0"
            identity = json.loads((folder / "config.json").read_text())["identity"]
            self.assertEqual(identity["c4_dependencies"], versions)
            metrics = dict(identity, status="complete", epochs_completed=config["epochs"],
                           c4_accuracy=0.8, upright_accuracy=0.8, rotation_agreement=1,
                           training_seconds=3)
            train.atomic_json(folder / "metrics.json", metrics)
            self.assertEqual(summarize.collect(tmp, config, ["c4"]), [metrics])
            versions["escnn"] = "second"
            with self.assertRaisesRegex(ValueError, "configuration, split, or source"):
                train.run_training(**options, resume=True)
            execute.assert_called_once()
            with self.assertRaisesRegex(ValueError, "dependency versions"):
                train.evaluate_run(folder, device="cpu")
            with self.assertRaisesRegex(ValueError, "dependency versions"):
                summarize.collect(tmp, config, ["c4"])
