"""C4 group convolutions on the pixel lattice, with escnn regular fields."""

import math

from escnn import gspaces, nn as enn
import torch
from torch import nn
from torch.nn import functional as F


class QuarterTurnConv(nn.Module):
    """Learn one 3x3 filter per output field, then tie its four orientations."""

    def __init__(self, in_type, out_type):
        super().__init__()
        self.in_type = in_type
        self.out_type = out_type
        self.lifting = in_type.size == 1
        self.weight = nn.Parameter(torch.empty(len(out_type), in_type.size, 3, 3))
        self.bias = nn.Parameter(torch.empty(len(out_type)))
        # Match the fan-in convention of torch.nn.Conv2d in A and B.
        bound = 1 / math.sqrt(in_type.size * 9)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, field):
        if field.type != self.in_type:
            raise ValueError("Unexpected C4 input representation")
        kernels = [self.weight]
        for k in range(1, 4):
            kernel = torch.rot90(self.weight, k, (-2, -1))
            if not self.lifting:
                # Output orientation k sees input orientation j through the
                # reference filter for (j - k) mod 4, independently per field.
                kernel = kernel.unflatten(1, (-1, 4)).roll(k, dims=2).flatten(1, 2)
            kernels.append(kernel)
        weight = torch.stack(kernels, dim=1).flatten(0, 1)
        features = F.conv2d(field.tensor, weight, self.bias.repeat_interleave(4), padding=1)
        return enn.GeometricTensor(features, self.out_type)


class C4Classifier(nn.Module):
    convolutional_depth = 3

    def __init__(self, widths):
        super().__init__()
        plane = gspaces.rot2dOnR2(N=4)
        self.input_type = enn.FieldType(plane, [plane.trivial_repr])
        previous = self.input_type
        self.blocks = nn.ModuleList()
        for depth, width in enumerate(widths):
            current = enn.FieldType(plane, [plane.regular_repr] * width)
            layers = [QuarterTurnConv(previous, current), enn.ReLU(current)]
            if depth < 2:
                # 28 -> 14 -> 7 partitions both axes into whole 2x2 windows.
                layers.append(enn.PointwiseMaxPool(current, kernel_size=2, stride=2))
            self.blocks.append(nn.Sequential(*layers))
            previous = current
        self.classifier = nn.Linear(widths[-1], 10)

    def feature_maps(self, images):
        field = enn.GeometricTensor(images, self.input_type)
        outputs = []
        for block in self.blocks:
            field = block(field)
            outputs.append(field.tensor)
        return tuple(outputs)

    def forward(self, images):
        features = self.feature_maps(images)[-1]
        # One maximum per regular field, then average over the spatial orbit.
        pooled = features.unflatten(1, (-1, 4)).max(dim=2).values
        return self.classifier(pooled.mean(dim=(-2, -1)))


def build_model(config):
    # A regular-to-regular filter has four input orientations. Halving both
    # field counts keeps the number of independent weights close to A/B.
    return C4Classifier([width // 2 for width in config["channels"]])
