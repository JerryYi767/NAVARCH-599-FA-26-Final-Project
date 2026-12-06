"""Offline C4 checks on asymmetric inputs and independent numeric oracles."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import torch

from rotation_project.config import load_config
from rotation_project.models import build_model
from scripts.verify_symmetry import check_gradients, check_symmetry, errors, rotate_features


class SymmetryTests(unittest.TestCase):
    def test_regular_action_wraps_within_each_field_and_rotates_space(self):
        features = torch.zeros(1, 8, 5, 5)
        features[0, 3, 0, 1] = 2
        features[0, 4, 2, 4] = 3
        expected = torch.zeros_like(features)
        expected[0, 0, 3, 0] = 2
        expected[0, 5, 0, 2] = 3
        self.assertTrue(torch.equal(rotate_features(features, 1), expected))

    def test_tolerance_is_per_image_and_relative_error_handles_zeros(self):
        reference = torch.tensor([[10000.0], [0.0]])
        self.assertEqual(errors(reference, reference)["max_rel"], 0)
        self.assertTrue(errors(torch.tensor([[10000.01], [0.0]]), reference)["passed"])
        self.assertFalse(errors(torch.tensor([[10000.0], [0.01]]), reference)["passed"])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            errors(torch.full_like(reference, float("nan")), reference)

    def test_equal_predictions_do_not_hide_a_logit_error(self):
        class CornerModel(torch.nn.Module):
            def feature_maps(self, images):
                return tuple(images.new_zeros((len(images), 4, n, n)) for n in (14, 7, 7))

            def forward(self, images):
                logits = images.new_zeros((len(images), 10))
                logits[:, 0] = 2 + images[:, 0, 0, 0]
                return logits

        images = torch.zeros(2, 1, 28, 28)
        images[:, :, 0, 0] = 1
        report = check_symmetry(CornerModel(), images)
        self.assertFalse(report["passed"])
        self.assertTrue(report["turns"][0]["passed"])
        for turn in report["turns"][1:]:
            self.assertEqual(turn["checks"]["logits"]["max_abs"], 1)
            self.assertFalse(turn["checks"]["logits"]["passed"])

    @unittest.skipUnless(find_spec("escnn"), "C4 model requires escnn")
    def test_c4_three_blocks_logits_and_backward(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "protocol.json")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            model = build_model("c4", config)
            images = torch.rand(6, 1, 28, 28) * 2 - 1
            report = check_symmetry(model, images)
            self.assertFalse(model.training)
            self.assertEqual([t["degrees"] for t in report["turns"]], [0, 90, 180, 270])
            for turn in report["turns"]:
                self.assertEqual(set(turn["checks"]), {"block_1", "block_2", "block_3", "logits"})
                self.assertTrue(turn["passed"], turn)
            gradients = check_gradients(model, images, torch.arange(len(images)))
            self.assertTrue(model.training)
            self.assertTrue(gradients["passed"], gradients)
            self.assertEqual(gradients["parameter_tensors"], gradients["gradient_tensors"])


if __name__ == "__main__":
    unittest.main()
