"""Pixel-exact quarter turns and four-orientation evaluation without ensembling."""

import torch
from torch.nn import functional as F


def rotate_batch(images, turns):
    """Apply each image's own counterclockwise quarter turn, without interpolation."""
    if images.ndim != 4 or images.shape[-1] != images.shape[-2]:
        raise ValueError("Expected square images with shape [B,C,H,W]")
    if turns.ndim != 1 or len(turns) != len(images) or turns.dtype != torch.long:
        raise ValueError("turns must be a torch.long vector of length B")
    if torch.any((turns < 0) | (turns > 3)).item():
        raise ValueError("Quarter turns must lie in 0..3")
    variants = torch.stack([torch.rot90(images, k, (-2, -1)) for k in range(4)], dim=1)
    return variants[torch.arange(len(images), device=images.device), turns.to(images.device)]


@torch.inference_mode()
def evaluate(model, images, labels, batch_size=512):
    """Mean of four individual-view accuracies; agreement means all four agree."""
    if len(images) != len(labels) or len(images) == 0 or batch_size < 1:
        raise ValueError("Evaluation requires nonempty matching data and positive batch_size")
    previous_mode = model.training
    model.eval()
    correct = torch.zeros(4, dtype=torch.long, device=images.device)
    agreement = torch.zeros((), dtype=torch.long, device=images.device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=images.device)
    class_counts = torch.bincount(labels, minlength=10)
    class_correct = torch.zeros((4, 10), dtype=torch.long, device=images.device)
    try:
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size]
            y = labels[start:start + batch_size]
            rotated = torch.cat([torch.rot90(x, k, (-2, -1)) for k in range(4)])
            logits = model(rotated)
            if logits.shape != (4 * len(x), 10):
                raise ValueError(f"Model returned {tuple(logits.shape)}, expected {(4 * len(x), 10)}")
            if not torch.isfinite(logits).all().item():
                raise ValueError("Model returned nonfinite logits")
            loss_sum += F.cross_entropy(logits, y.repeat(4), reduction="sum").double()
            predictions = logits.argmax(dim=1).reshape(4, len(x))
            matches = predictions.eq(y.unsqueeze(0))
            correct += matches.sum(dim=1)
            agreement += predictions.eq(predictions[0:1]).all(dim=0).sum()
            for k in range(4):
                class_correct[k] += torch.bincount(y[matches[k]], minlength=10)
    finally:
        model.train(previous_mode)
    per_rotation = (correct.double() / len(images)).cpu().tolist()
    counts = class_counts.cpu().tolist()
    class_values = class_correct.cpu().tolist()
    return {
        "n_images": len(images),
        "upright_accuracy": per_rotation[0],
        "c4_accuracy": correct.sum().item() / (4 * len(images)),
        "per_rotation_accuracy": per_rotation,
        "rotation_agreement": agreement.item() / len(images),
        "c4_loss": loss_sum.item() / (4 * len(images)),
        "per_class_upright_accuracy": [class_values[0][i] / n if n else None for i, n in enumerate(counts)],
        "per_class_c4_accuracy": [sum(row[i] for row in class_values) / (4 * n) if n else None for i, n in enumerate(counts)],
        "class_counts": counts,
    }
