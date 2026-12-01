"""A/B share this exact three-convolution architecture; C is a separate plugin."""

import importlib
import torch
from torch import nn


class SmallCNN(nn.Module):
    """Three 3x3 Conv+ReLU blocks, two 2x2 pools, global mean, ten logits."""

    convolutional_depth = 3

    def __init__(self, channels=(16, 32, 64)):
        super().__init__()
        a, b, c = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, a, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(b, c, 3, padding=1), nn.ReLU(),
        )
        self.classifier = nn.Linear(c, 10)

    def forward(self, images):
        return self.classifier(self.features(images).mean(dim=(-2, -1)))


def num_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(method, config):
    if method in ("cnn", "cnn_aug"):
        return SmallCNN(config["channels"])
    if method != "c4":
        raise ValueError(f"Unknown method: {method}")
    try:
        plugin = importlib.import_module("rotation_project.equivariant")
    except ModuleNotFoundError as exc:
        if exc.name != "rotation_project.equivariant":
            raise
        raise RuntimeError(
            "C4 model is not implemented yet. The classmate must add "
            "rotation_project/equivariant.py with build_model(config)."
        ) from exc
    model = plugin.build_model(config)
    if not isinstance(model, nn.Module):
        raise TypeError("The C4 factory must return a torch.nn.Module")
    if getattr(model, "convolutional_depth", None) != 3:
        raise ValueError("The C4 model must expose convolutional_depth = 3")
    # fork_rng prevents the reference model from consuming the training RNG.
    with torch.random.fork_rng(devices=[]):
        reference_count = num_parameters(SmallCNN(config["channels"]))
    count = num_parameters(model)
    if abs(count / reference_count - 1) > 0.10:
        raise ValueError(f"C4 model has {count} parameters; must be within 10% of {reference_count}")
    return model
