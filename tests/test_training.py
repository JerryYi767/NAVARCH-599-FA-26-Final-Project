import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from rotation_project import data, train
from tests.test_protocol import protocol_config


class RecordingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 10)
        self.seen = []

    def forward(self, images):
        means = images.mean(dim=(1, 2, 3))
        self.seen.extend(means.detach().cpu().round().long().tolist())
        return self.linear(means[:, None])


class TrainingEpochTests(unittest.TestCase):
    def test_augmentation_does_not_change_source_order_or_shuffle_rng(self):
        # Constant-valued images retain their unique identity under all rotations.
        images = torch.arange(30, dtype=torch.float32).view(30, 1, 1, 1).expand(30, 1, 28, 28).clone()
        labels = torch.arange(30) % 10
        train.seed_everything(9)
        plain = RecordingClassifier()
        augmented = copy.deepcopy(plain)
        shuffle_a = torch.Generator().manual_seed(100)
        shuffle_b = torch.Generator().manual_seed(100)
        aug_a = torch.Generator().manual_seed(101)
        aug_b = torch.Generator().manual_seed(101)
        initial_aug = aug_a.get_state().clone()
        optimizer_a = torch.optim.Adam(plain.parameters(), lr=0.001)
        optimizer_b = torch.optim.Adam(augmented.parameters(), lr=0.001)
        for _ in range(2):
            train.train_epoch(plain, images, labels, optimizer_a, 7, shuffle_a, aug_a, augment=False)
            train.train_epoch(augmented, images, labels, optimizer_b, 7, shuffle_b, aug_b, augment=True)
        self.assertEqual(plain.seen, augmented.seen)
        self.assertEqual(len(plain.seen), 60)
        self.assertEqual(sorted(plain.seen[:30]), list(range(30)))
        self.assertEqual(sorted(plain.seen[30:]), list(range(30)))
        self.assertTrue(torch.equal(shuffle_a.get_state(), shuffle_b.get_state()))
        self.assertTrue(torch.equal(initial_aug, aug_a.get_state()))
        self.assertFalse(torch.equal(initial_aug, aug_b.get_state()))

    def test_epoch_really_updates_weights_and_reports_finite_metrics(self):
        train.seed_everything(31)
        model = RecordingClassifier()
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        images = torch.arange(11, dtype=torch.float32).view(11, 1, 1, 1).expand(11, 1, 28, 28).clone()
        labels = torch.arange(11) % 10
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        result = train.train_epoch(
            model, images, labels, optimizer, 4,
            torch.Generator().manual_seed(12), torch.Generator().manual_seed(13),
            augment=False,
        )
        self.assertTrue(any(not torch.equal(before[name], value) for name, value in model.named_parameters()))
        self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
        self.assertGreaterEqual(result["accuracy"], 0)
        self.assertLessEqual(result["accuracy"], 1)
        self.assertGreaterEqual(result["seconds"], 0)
        self.assertEqual(len(model.seen), 11)
        self.assertTrue(model.training)


class RunIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.config = protocol_config()
        self.config.update(sizes=[20], val_size=20, epochs=3, batch_size=7,
                           eval_batch_size=8, seeds=[0], channels=[2, 4, 8], cpu_threads=1)
        generator = torch.Generator().manual_seed(442)
        self.images = torch.randint(0, 256, (60, 1, 28, 28), dtype=torch.uint8, generator=generator)
        self.labels = torch.arange(60) % 10
        self.test_images = torch.randint(0, 256, (10, 1, 28, 28), dtype=torch.uint8, generator=generator)
        self.test_labels = torch.arange(10)
        self.manifest = data.make_splits(self.labels, [20], 20, self.config["dataset_seed"])

    def loader(self, _directory, train=True):
        return (self.images, self.labels) if train else (self.test_images, self.test_labels)

    def run_pipeline(self, directory, resume=False, config=None):
        return train.run_training(config or self.config, "cnn_aug", 20, 0,
                                  data_dir="synthetic", splits_dir="synthetic",
                                  runs_dir=directory, device="cpu", resume=resume)

    def test_checkpoint_uses_validation_only_and_keeps_earlier_tie(self):
        validation_scores = [0.8, 0.8, 0.7]
        evaluation_calls = []
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "cnn_aug" / "n20" / "seed0"

            def loader_checked(path, train=True):
                if not train:
                    # Test data must remain unloaded until every selection epoch finished.
                    self.assertEqual(len(evaluation_calls), 3)
                return self.loader(path, train=train)

            def prescribed_evaluation(model, images, labels, batch_size):
                call = len(evaluation_calls)
                evaluation_calls.append(len(images))
                if call < 3:
                    self.assertEqual(len(images), 20)
                    score = validation_scores[call]
                else:
                    self.assertEqual(call, 3)
                    self.assertEqual(len(images), 10)
                    selected = torch.load(run / "best.pt", weights_only=True)
                    self.assertEqual(selected["epoch"], 1)
                    for name, tensor in model.state_dict().items():
                        self.assertTrue(torch.equal(tensor.cpu(), selected["model"][name]))
                    score = 0.25
                return {"c4_accuracy": score, "upright_accuracy": score, "c4_loss": 1.0}

            with patch.object(train, "prepare_splits", return_value=self.manifest), \
                    patch.object(train, "load_raw", side_effect=loader_checked), \
                    patch.object(train, "evaluate", side_effect=prescribed_evaluation), \
                    patch.object(train, "source_hash", return_value="synthetic-test-source"):
                result = self.run_pipeline(directory)
            self.assertEqual(evaluation_calls, [20, 20, 20, 10])
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["best_validation_c4_accuracy"], 0.8)
            self.assertEqual(result["c4_accuracy"], 0.25)
            self.assertEqual(result["epochs_completed"], 3)

    def test_interrupted_resume_matches_uninterrupted_training_exactly(self):
        real_train_epoch = train.train_epoch
        calls = 0

        def interrupt_second_epoch(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("synthetic interruption after one completed epoch")
            return real_train_epoch(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            full_root = Path(directory) / "full"
            resume_root = Path(directory) / "resumed"
            with patch.object(train, "prepare_splits", return_value=self.manifest), \
                    patch.object(train, "load_raw", side_effect=self.loader), \
                    patch.object(train, "source_hash", return_value="synthetic-test-source"):
                full = self.run_pipeline(full_root)
                with patch.object(train, "train_epoch", side_effect=interrupt_second_epoch):
                    with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                        self.run_pipeline(resume_root)
                partial = resume_root / "cnn_aug" / "n20" / "seed0"
                self.assertTrue((partial / "failure.json").is_file())
                self.assertFalse((partial / ".run.lock").exists())
                self.assertFalse((partial / "metrics.json").exists())
                resumed = self.run_pipeline(resume_root, resume=True)
            full_checkpoint = torch.load(full_root / "cnn_aug/n20/seed0/last.pt", weights_only=True)
            resumed_checkpoint = torch.load(resume_root / "cnn_aug/n20/seed0/last.pt", weights_only=True)
            for name, tensor in full_checkpoint["model"].items():
                self.assertTrue(torch.equal(tensor, resumed_checkpoint["model"][name]), name)
            for left, right in zip(full_checkpoint["history"], resumed_checkpoint["history"]):
                for key in ["epoch", "train_loss", "train_accuracy", "validation_c4_accuracy", "validation_c4_loss"]:
                    self.assertEqual(left[key], right[key], key)
            for key in ["c4_accuracy", "upright_accuracy", "rotation_agreement", "best_epoch"]:
                self.assertEqual(full[key], resumed[key], key)

    def test_completed_resume_skips_training_but_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(train, "prepare_splits", return_value=self.manifest), \
                    patch.object(train, "load_raw", side_effect=self.loader), \
                    patch.object(train, "source_hash", return_value="synthetic-test-source"):
                first = self.run_pipeline(directory)
                run = Path(directory) / "cnn_aug" / "n20" / "seed0"
                before = {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()}
                with patch.object(train, "train_epoch", side_effect=AssertionError("Completed run trained again")):
                    second = self.run_pipeline(directory, resume=True)
                self.assertEqual(first, second)
                self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir() if path.is_file()})
                with self.assertRaises(FileExistsError):
                    self.run_pipeline(directory, resume=False)
                changed = copy.deepcopy(self.config)
                changed["learning_rate"] *= 2
                with self.assertRaisesRegex(ValueError, "configuration, split, or source"):
                    self.run_pipeline(directory, resume=True, config=changed)
                with patch.object(train, "source_hash", return_value="changed-source"):
                    with self.assertRaises(ValueError):
                        self.run_pipeline(directory, resume=True)
                corrupt = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                corrupt["seed"] = 99
                (run / "metrics.json").write_text(json.dumps(corrupt), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "identity is inconsistent"):
                    self.run_pipeline(directory, resume=True)


if __name__ == "__main__":
    unittest.main()
