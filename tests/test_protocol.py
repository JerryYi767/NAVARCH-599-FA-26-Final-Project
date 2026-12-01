import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import rotation_project
from rotation_project import config, data, metrics, models, train
from tests.helpers import RotationOracle, oracle_images


def protocol_config():
    root = Path(rotation_project.__file__).resolve().parent.parent
    return config.load_config(root / "configs" / "protocol.json")


class SplitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same class counts as the real train set, but no downloaded examples.
        cls.labels = np.repeat(np.arange(10, dtype=np.int64), 6000)
        cls.sizes = [1000, 5000, 20000]
        cls.manifest = data.make_splits(cls.labels, cls.sizes, 6000, 599)

    def test_validation_is_balanced_and_all_subsets_are_nested_disjoint(self):
        manifest = self.manifest
        validation = np.array(manifest["validation"])
        self.assertEqual(len(validation), 6000)
        self.assertEqual(len(set(validation)), 6000)
        np.testing.assert_array_equal(np.bincount(self.labels[validation], minlength=10), [600] * 10)
        previous = set()
        for size in self.sizes:
            indices = np.array(manifest["train"][str(size)])
            current = set(indices)
            self.assertEqual(len(indices), size)
            self.assertEqual(len(current), size)
            self.assertFalse(current.intersection(validation))
            self.assertTrue(previous.issubset(current))
            self.assertGreaterEqual(int(indices.min()), 0)
            self.assertLess(int(indices.max()), len(self.labels))
            np.testing.assert_array_equal(np.bincount(self.labels[indices], minlength=10), [size // 10] * 10)
            previous = current

    def test_split_is_reproducible_but_seed_changes_membership(self):
        again = data.make_splits(self.labels, self.sizes, 6000, 599)
        self.assertEqual(again, self.manifest)
        other = data.make_splits(self.labels, self.sizes, 6000, 600)
        self.assertNotEqual(set(other["validation"]), set(self.manifest["validation"]))
        self.assertNotEqual(other["split_sha256"], self.manifest["split_sha256"])

    def test_json_roundtrip_and_manifest_validation(self):
        restored = json.loads(json.dumps(self.manifest))
        data.validate_splits(restored, self.labels, self.sizes, 6000, 599)

    def test_corrupt_indices_and_wrong_dataset_are_rejected(self):
        corrupted = copy.deepcopy(self.manifest)
        corrupted["train"]["1000"][0] = corrupted["validation"][0]
        with self.assertRaises(ValueError):
            data.validate_splits(corrupted, self.labels, self.sizes, 6000, 599)
        changed_labels = self.labels.copy()
        changed_labels[[0, -1]] = changed_labels[[-1, 0]]
        with self.assertRaises(ValueError):
            data.validate_splits(self.manifest, changed_labels, self.sizes, 6000, 599)

    def test_changed_protocol_cannot_reuse_a_frozen_split(self):
        for sizes, val_size, seed in [([1000, 5000], 6000, 599), (self.sizes, 5000, 599), (self.sizes, 6000, 0)]:
            with self.subTest(sizes=sizes, val_size=val_size, seed=seed):
                with self.assertRaises(ValueError):
                    data.validate_splits(self.manifest, self.labels, sizes, val_size, seed)


class RotationContractTests(unittest.TestCase):
    def test_every_turn_is_a_pixel_permutation_and_input_is_unchanged(self):
        images = torch.arange(4 * 28 * 28).reshape(4, 1, 28, 28).float()
        original = images.clone()
        turns = torch.tensor([0, 1, 2, 3])
        actual = metrics.rotate_batch(images, turns)
        for index, turn in enumerate(turns.tolist()):
            self.assertTrue(torch.equal(actual[index], torch.rot90(images[index], turn, (-2, -1))))
            self.assertTrue(torch.equal(actual[index].flatten().sort().values, images[index].flatten().sort().values))
        self.assertTrue(torch.equal(images, original))

    def test_inverse_turn_recovers_every_source_pixel(self):
        generator = torch.Generator().manual_seed(68)
        images = torch.randint(-500, 500, (29, 1, 28, 28), generator=generator).float()
        turns = torch.randint(0, 4, (29,), generator=generator)
        rotated = metrics.rotate_batch(images, turns)
        restored = metrics.rotate_batch(rotated, (-turns) % 4)
        self.assertTrue(torch.equal(restored, images))


class MetricOracleTests(unittest.TestCase):
    def test_equal_integer_correct_counts_produce_exactly_equal_selection_scores(self):
        # These distributions have the same 20,000 correct views, but averaging
        # four floating point accuracies produces a one-ULP difference.
        images = torch.arange(6000).float().view(-1, 1, 1, 1).expand(-1, 1, 28, 28).clone()
        images[:, 0, 0, 0] = 10000
        labels = torch.zeros(6000, dtype=torch.long)
        scores = []
        for counts in ([4185, 4555, 5295, 5965], [5000, 5000, 5000, 5000]):
            model = RotationOracle()
            answers = torch.zeros(6000, 4, 10)
            answers[:, :, 1] = 1
            for k, count in enumerate(counts):
                answers[:count, k, 0] = 2
            model.answers = answers
            scores.append(metrics.evaluate(model, images, labels)['c4_accuracy'])
        self.assertEqual(scores[0], 20000 / 24000)
        self.assertEqual(scores[0], scores[1])

    def test_four_view_accuracy_is_not_logit_ensembling(self):
        images, labels = oracle_images()
        model = RotationOracle()
        result = metrics.evaluate(model, images, labels, batch_size=2)
        self.assertAlmostEqual(result["upright_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["c4_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["rotation_agreement"], 1 / 3)
        for actual in result["per_rotation_accuracy"]:
            self.assertAlmostEqual(actual, 2 / 3)
        ensemble = torch.stack([model(torch.rot90(images, k, (-2, -1))) for k in range(4)]).mean(0)
        ensemble_accuracy = (ensemble.argmax(-1) == labels).float().mean().item()
        self.assertAlmostEqual(ensemble_accuracy, 1 / 3, places=6)
        self.assertNotAlmostEqual(result["c4_accuracy"], ensemble_accuracy, places=3)
        expected_ce = torch.nn.functional.cross_entropy(
            torch.cat([model(torch.rot90(images, k, (-2, -1))) for k in range(4)]), labels.repeat(4)
        ).item()
        self.assertAlmostEqual(result["c4_loss"], expected_ce, places=5)

    def test_metrics_do_not_change_with_uneven_batch_boundaries(self):
        images, labels = oracle_images()
        result1 = metrics.evaluate(RotationOracle(), images, labels, batch_size=1)
        result2 = metrics.evaluate(RotationOracle(), images, labels, batch_size=2)
        result3 = metrics.evaluate(RotationOracle(), images, labels, batch_size=5)
        for key in ["upright_accuracy", "c4_accuracy", "rotation_agreement", "c4_loss"]:
            self.assertAlmostEqual(result1[key], result2[key], places=5)
            self.assertAlmostEqual(result1[key], result3[key], places=5)

    def test_evaluation_uses_eval_mode_then_restores_previous_mode(self):
        class ModeAwareOracle(RotationOracle):
            def forward(self, images):
                if self.training:
                    raise AssertionError("Evaluation called a model in training mode")
                return super().forward(images)

        images, labels = oracle_images()
        model = ModeAwareOracle()
        for prior_mode in [True, False]:
            model.train(prior_mode)
            metrics.evaluate(model, images, labels, batch_size=2)
            self.assertEqual(model.training, prior_mode)

    def test_class_metrics_use_the_correct_class_denominators(self):
        images, labels = oracle_images()
        result = metrics.evaluate(RotationOracle(), images, labels, batch_size=2)
        self.assertEqual(result["per_class_upright_accuracy"][:3], [1.0, 1.0, 0.0])
        self.assertEqual(result["per_class_c4_accuracy"][:3], [1.0, 0.25, 0.75])
        self.assertTrue(all(v is None for v in result["per_class_c4_accuracy"][3:]))


class ModelAndConfigurationTests(unittest.TestCase):
    def test_plain_and_augmented_models_start_with_identical_weights(self):
        cfg = protocol_config()
        train.seed_everything(17)
        plain = models.build_model("cnn", cfg)
        train.seed_everything(17)
        augmented = models.build_model("cnn_aug", cfg)
        self.assertEqual(set(plain.state_dict()), set(augmented.state_dict()))
        for name, tensor in plain.state_dict().items():
            self.assertTrue(torch.equal(tensor, augmented.state_dict()[name]), name)
        self.assertEqual(models.num_parameters(plain), models.num_parameters(augmented))
        self.assertEqual(tuple(plain(torch.zeros(7, 1, 28, 28)).shape), (7, 10))

    def test_invalid_configuration_is_rejected_before_training(self):
        base = protocol_config()
        bad_values = {
            "epochs": 0,
            "batch_size": -1,
            "eval_batch_size": 0,
            "sizes": [1000, 1000],
            "seeds": [0, 0],
            "learning_rate": 0,
            "val_size": 5999,
        }
        for key, value in bad_values.items():
            with self.subTest(key=key):
                cfg = copy.deepcopy(base)
                cfg[key] = value
                with self.assertRaises(ValueError):
                    config.validate_config(cfg)

    def test_unimplemented_c4_fails_instead_of_running_a_baseline(self):
        missing = ModuleNotFoundError("synthetic missing module")
        missing.name = "rotation_project.equivariant"
        with patch.object(models.importlib, "import_module", side_effect=missing):
            with self.assertRaisesRegex(RuntimeError, "C4.*not implemented"):
                models.build_model("c4", protocol_config())

    def test_c4_parameter_and_depth_contract_is_enforced(self):
        cfg = protocol_config()
        too_large = models.SmallCNN([32, 64, 128])
        with patch.object(models.importlib, "import_module", return_value=SimpleNamespace(build_model=lambda _: too_large)):
            with self.assertRaisesRegex(ValueError, "parameters"):
                models.build_model("c4", cfg)
        wrong_depth = models.SmallCNN(cfg["channels"])
        wrong_depth.convolutional_depth = 2
        with patch.object(models.importlib, "import_module", return_value=SimpleNamespace(build_model=lambda _: wrong_depth)):
            with self.assertRaisesRegex(ValueError, "depth"):
                models.build_model("c4", cfg)


if __name__ == "__main__":
    unittest.main()
