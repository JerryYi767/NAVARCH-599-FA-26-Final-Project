"""Check C4 feature equivariance, logit invariance and training gradients."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rotation_project import train
from rotation_project.config import load_config, validate_config
from rotation_project.data import load_raw, normalize_images, validate_splits
from rotation_project.models import build_model, num_parameters


ATOL = 1e-5
RTOL = 1e-5


def rotate_features(features, k):
    """Each regular field stores four contiguous orientations, counterclockwise."""
    fields = features.unflatten(1, (-1, 4))
    return torch.rot90(fields, k, (-2, -1)).roll(k, dims=2).flatten(1, 2)


def errors(actual, expected):
    """Apply a separate infinity-norm bound to each image in the batch."""
    if actual.shape != expected.shape or actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise ValueError("Expected matching float32 tensors")
    difference = (actual - expected).abs().flatten(1).amax(1)
    scale = expected.abs().flatten(1).amax(1)
    if not torch.isfinite(difference).all().item():
        raise ValueError("Nonfinite symmetry error")
    relative = difference / scale.clamp_min(torch.finfo(expected.dtype).eps)
    tolerance = ATOL + RTOL * scale
    return {
        "max_abs": difference.max().item(),
        "max_rel": relative.max().item(),
        "max_error_over_tolerance": (difference / tolerance).max().item(),
        "passed": bool((difference <= tolerance).all().item()),
    }


@torch.no_grad()
def check_symmetry(model, images):
    """Use independent model calls for the reference and all four rotations."""
    model.eval()
    reference = model.feature_maps(images)
    logits = model(images)
    if logits.shape != (len(images), 10) or len(reference) != 3:
        raise ValueError("Expected three feature maps and [B,10] logits")
    for features, size in zip(reference, (14, 7, 7)):
        if (features.ndim != 4 or features.shape[0] != len(images) or features.shape[1] % 4
                or features.shape[-2:] != (size, size)):
            raise ValueError(f"Unexpected regular field shape: {tuple(features.shape)}")

    turns = []
    for k in range(4):
        rotated = torch.rot90(images, k, (-2, -1))
        observed = model.feature_maps(rotated)
        checks = {
            f"block_{i}": errors(actual, rotate_features(original, k))
            for i, (actual, original) in enumerate(zip(observed, reference, strict=True), start=1)
        }
        checks["logits"] = errors(model(rotated), logits)
        turns.append({"degrees": 90 * k, "checks": checks,
                      "passed": all(check["passed"] for check in checks.values())})
    return {
        "mode": "eval", "dtype": str(images.dtype), "n_images": len(images),
        "feature_shapes": [list(x.shape[1:]) for x in reference],
        "atol": ATOL, "rtol": RTOL, "turns": turns,
        "passed": all(turn["passed"] for turn in turns),
    }


def check_gradients(model, images, labels):
    """Run one training backward pass without an optimizer step."""
    model.train()
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradients = [p.grad for p in parameters if p.grad is not None]
    if len(gradients) != len(parameters) or not gradients:
        raise ValueError("Missing gradients for trainable parameters")
    norm = torch.stack([g.double().norm() for g in gradients]).norm()
    if not torch.isfinite(loss).item() or not torch.isfinite(norm).item():
        raise ValueError("Nonfinite training loss or gradients")
    return {
        "mode": "train", "n_images": len(images), "loss": loss.item(),
        "parameter_tensors": len(parameters), "gradient_tensors": len(gradients),
        "gradient_l2": norm.item(), "passed": norm.item() > 0,
    }


def validation_batch(data_dir, splits_dir, config):
    images, labels = load_raw(data_dir, train=True)
    manifest = json.loads((splits_dir / "splits.json").read_text(encoding="utf-8"))
    validate_splits(manifest, labels, config["sizes"], config["val_size"], config["dataset_seed"])
    validation = torch.tensor(manifest["validation"])
    classes = labels[validation]
    indices = torch.cat([validation[classes == label][:2] for label in range(10)])
    return normalize_images(images[indices]), indices.tolist(), manifest["split_sha256"]


def load_selected(model, run_dir, identity, config, split_hash):
    from rotation_project.c4_environment import verify_dependencies

    if (identity["method"] != "c4" or identity["config_sha256"] != train._json_hash(config)
            or identity["source_sha256"] != train.source_hash("c4") or identity["split_sha256"] != split_hash):
        raise ValueError("Expected a C4 run matching the current configuration, source and split")
    verify_dependencies(identity)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if (checkpoint["identity"] != identity or metrics["status"] != "complete"
            or any(metrics.get(key) != value for key, value in identity.items())
            or checkpoint["epoch"] != metrics["best_epoch"]):
        raise ValueError("Selected checkpoint does not match the completed run")
    model.load_state_dict(checkpoint["model"])
    return {"identity": identity, "epoch": checkpoint["epoch"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--run-dir", type=Path, help="Use best.pt from a completed C4 run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new report path: {args.output} already exists")
    if args.run_dir:
        record = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
        config = validate_config(record["protocol"])
        seed = record["identity"]["seed"]
    else:
        config = load_config("configs/protocol.json")
        seed = config["seeds"][0]

    device = train.choose_device(args.device)
    train.seed_everything(seed, config["cpu_threads"])
    model = build_model("c4", config).to(device)
    images, indices, split_hash = validation_batch(args.data_dir, args.splits_dir, config)
    weights = {"initial_seed": seed}
    if args.run_dir:
        weights = load_selected(model, args.run_dir, record["identity"], config, split_hash)
    images = images.to(device)
    random_seed = config["dataset_seed"]
    generator = torch.Generator().manual_seed(random_seed)
    random_images = (2 * torch.rand(20, 1, 28, 28, generator=generator) - 1).to(device)
    random_labels = torch.randint(10, (len(random_images),), generator=generator).to(device)
    report = {
        "weights": weights, "parameter_count": num_parameters(model),
        "source_sha256": train.source_hash("c4"), "environment": train.environment(device),
        "split_sha256": split_hash, "validation_indices": indices, "random_seed": random_seed,
        "error_definition": "Per image: d = max |actual - expected|, s = max |expected|. "
                            "max_rel is the largest d / max(s, float32 eps). Require d <= atol + rtol * s.",
        "random": check_symmetry(model, random_images),
        "validation": check_symmetry(model, images),
        "backward": {"input": "random", **check_gradients(model, random_images, random_labels)},
    }
    report["passed"] = all(report[name]["passed"] for name in ("random", "validation", "backward"))
    train.atomic_json(args.output, report)
    print(f"C4 symmetry and gradients: {'PASS' if report['passed'] else 'FAIL'} ({args.output})")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
