"""Small synthetic oracles; no Fashion-MNIST files or network access needed."""

import torch
from torch import nn


class RotationOracle(nn.Module):
    """Decode sample identity/rotation from pixels and return prescribed logits.

    Samples 0/1/2 have true labels 0/1/2. Their predictions across k=0,1,2,3
    are [0,0,0,0], [1,2,2,2], and [3,2,2,2]. This yields 2/3 accuracy at
    every angle and 1/3 all-angle agreement. Confidence deliberately differs
    across angles, so averaging logits instead yields only 1/3 accuracy.
    """

    def __init__(self):
        super().__init__()
        logits = torch.zeros(3, 4, 10)
        logits[0, :, 0] = 10.0
        logits[1, 0, 1] = 1.0
        logits[1, 1:, 2] = 10.0
        logits[2, 0, 3] = 100.0
        logits[2, 1:, 2] = 1.0
        self.register_buffer("answers", logits)

    def forward(self, images):
        identities = images[:, 0, 14, 14].long()
        # torch.rot90's counterclockwise order from an initial top-left marker.
        corners = torch.stack(
            [images[:, 0, 0, 0], images[:, 0, -1, 0],
             images[:, 0, -1, -1], images[:, 0, 0, -1]],
            dim=1,
        )
        rotations = corners.argmax(dim=1)
        return self.answers[identities, rotations]


def oracle_images():
    images = torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1).expand(3, 1, 28, 28).clone()
    images[:, 0, 0, 0] = 1000.0
    return images, torch.tensor([0, 1, 2])


def tiny_classification_data(count=80):
    """Deterministic nontrivial images; sufficient for a real backprop smoke test."""
    generator = torch.Generator().manual_seed(9941)
    labels = torch.arange(count) % 10
    images = torch.rand(count, 1, 28, 28, generator=generator)
    images[:, :, 10:18, 10:18] += labels[:, None, None, None].float() / 10
    return images, labels
