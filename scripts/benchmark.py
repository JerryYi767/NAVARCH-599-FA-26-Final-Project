"""Compare 30-epoch training costs and synchronized single-view inference."""

import argparse
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rotation_project import train
from rotation_project.config import load_config
from rotation_project.data import load_raw, normalize_images, validate_splits
from rotation_project.models import build_model
from scripts import summarize
import torch


METHODS = ("cnn", "cnn_aug", "c4")
BATCH = 128
SEED = 0
ORDERS = tuple(permutations(METHODS))
WARMUP = 30
REPEATS = 120


def training_costs(rows, current):
    """Combine times only on the same backend and machine as the benchmark."""
    for row in rows:
        for key, value in current.items():
            if key not in row["environment"] or row["environment"][key] != value:
                raise ValueError(f"Timing environment mismatch in {row['method']}: {key}")
        train_time, val_time = row["train_seconds"], row["validation_seconds"]
        if not (train_time > 0 and val_time > 0 and
                math.isclose(train_time + val_time, row["training_seconds"])):
            raise ValueError("Invalid train/validation time breakdown")

    summary = summarize.aggregate(rows)
    for group in summary:
        runs = [row for row in rows if row["method"] == group["method"] and row["size"] == group["size"]]
        for field in ("train_seconds", "validation_seconds", "training_seconds"):
            times = [row[field] for row in runs]
            group[field + "_mean"] = statistics.mean(times)
            group[field + "_std"] = statistics.stdev(times)
    return summary


def validation_batch(data_dir, config, split_hash, device):
    images, labels = load_raw(data_dir, train=True)
    split = json.loads((ROOT / "splits/splits.json").read_text(encoding="utf-8"))
    validate_splits(split, labels, config["sizes"], config["val_size"], config["dataset_seed"])
    if split["split_sha256"] != split_hash:
        raise ValueError("Validation split differs from recorded runs")
    # The manifest is grouped by class. Draw across the entire validation set.
    order = torch.randperm(len(split["validation"]), generator=torch.Generator().manual_seed(SEED))
    indices = torch.tensor(split["validation"])[order[:BATCH]]
    return normalize_images(images[indices]).to(device)


def load_models(results, config, rows, device):
    checksums = json.loads((results / "SHA256SUMS.json").read_text(encoding="utf-8"))
    models = {}
    size = max(config["sizes"])
    for method in METHODS:
        row = next(r for r in rows if (r["method"], r["size"], r["seed"]) == (method, size, SEED))
        run = results / f"runs/{method}/n{size}/seed{SEED}"
        path = run / "best.pt"
        expected = checksums[path.relative_to(results).as_posix()]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        record = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if (record["protocol"] != config or saved["identity"] != record["identity"]
                or saved["epoch"] != row["best_epoch"]
                or any(row[k] != v for k, v in saved["identity"].items())):
            raise ValueError(f"Checkpoint differs from reported model: {path}")
        model = build_model(method, config)
        model.load_state_dict(saved["model"])
        models[method] = model.to(device).eval()
    return models


@torch.inference_mode()
def measure(models, batch):
    """Each method occupies every order position equally often."""
    records = []
    for step in range(-WARMUP, REPEATS):
        for position, method in enumerate(ORDERS[step % len(ORDERS)], start=1):
            model = models[method]
            train._sync(batch.device)
            start = time.perf_counter_ns()
            model(batch)
            train._sync(batch.device)
            elapsed = time.perf_counter_ns() - start
            if step >= 0:
                records.append({"round": step + 1, "position": position, "method": method,
                                "batch_ms": elapsed / 1e6})
    summary = []
    for method in METHODS:
        values = [r["batch_ms"] for r in records if r["method"] == method]
        q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
        summary.append({"method": method, "batch_size": len(batch), "batch_ms_median": median,
                        "batch_ms_q1": q1, "batch_ms_q3": q3})
    return records, summary


def plot(training, inference, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True, width_ratios=[1.45, 1])
    colors = {"cnn": "#27659E", "cnn_aug": "#C15A14", "c4": "#17765B"}
    sizes = sorted({row["size"] for row in training})
    markers = dict(zip(sizes, ("o", "s", "^"), strict=True))
    for result in inference:
        method = result["method"]
        rows = sorted((r for r in training if r["method"] == method), key=lambda r: r["size"])
        style = dict(color=colors[method], capsize=1.8, elinewidth=1.1,
                     markersize=7, markeredgecolor="white", markeredgewidth=0.6)
        left.plot([r["training_seconds_mean"] for r in rows], [100*r["c4_accuracy_mean"] for r in rows],
                  color=colors[method], linewidth=1.3)
        for row in rows:
            left.errorbar(row["training_seconds_mean"], 100*row["c4_accuracy_mean"],
                          xerr=row["training_seconds_std"], yerr=100*row["c4_accuracy_std"],
                          fmt=markers[row["size"]], **style)
        best = rows[-1]
        ms = result["batch_ms_median"]
        right.errorbar(ms, 100*best["c4_accuracy_mean"], fmt=markers[best["size"]],
                       xerr=[[ms - result["batch_ms_q1"]], [result["batch_ms_q3"] - ms]],
                       yerr=100*best["c4_accuracy_std"], **style)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(x=0.12, y=0.13)
    left.set_title("Training and validation", fontsize=11)
    left.set_xlabel("Time over 30 epochs (s)")
    left.set_ylabel("Mean C4 test accuracy (%)")
    right.set_title(f"Inference at {sizes[-1]:,} training images", fontsize=11)
    right.set_xlabel(f"Latency per {BATCH} images (ms)")
    methods = [Line2D([], [], color=colors[m], lw=2.5, label=summarize.LABELS[m]) for m in METHODS]
    counts = [Line2D([], [], marker=markers[n], color="#444", linestyle="", label=f"{n:,} images")
              for n in sizes]
    handles = [handle for pair in zip(methods, counts) for handle in pair]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(output / "accuracy_vs_cost.png", dpi=200)
    fig.savefig(output / "accuracy_vs_cost.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/combined"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cost"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    config = load_config(ROOT / "configs/protocol.json")
    device = train.choose_device(args.device)
    train.seed_everything(SEED, config["cpu_threads"])
    rows = summarize.collect(args.results_dir / "runs", config, METHODS)
    sources = {method: train.source_hash(method) for method in METHODS}
    summarize.validate_current_sources(rows, sources)
    current = train.environment(device)
    training = training_costs(rows, current)
    batch = validation_batch(args.data_dir, config, rows[0]["split_sha256"], device)
    models = load_models(args.results_dir, config, rows, device)
    records, inference = measure(models, batch)
    metadata = {
        "environment": current, "config_sha256": rows[0]["config_sha256"],
        "source_sha256": sources,
        "c4_dependencies": next(row["c4_dependencies"] for row in rows if row["method"] == "c4"),
        "split_sha256": rows[0]["split_sha256"],
        "training": ("Mean and sample SD across seeds. training_seconds = train_seconds + "
                     "validation_seconds over 30 epochs. Excludes data loading, checkpoint I/O "
                     "and test evaluation."),
        "training_seeds": config["seeds"], "inference_train_size": max(config["sizes"]),
        "checkpoint_seed": SEED, "validation_sample_seed": SEED, "batch_size": BATCH,
        "warmup_per_method": WARMUP, "repeats_per_method": REPEATS,
        "inference": ("One eval-mode float32 forward on the same upright, device-resident "
                      "validation batch. All six method orders cycle equally. Wall time via "
                      "perf_counter_ns with CUDA synchronization before and after each call. "
                      "Median and inclusive quartiles in milliseconds per batch."),
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        output = Path(temp) / "cost"
        output.mkdir()
        summarize.write_csv(output / "training.csv", training)
        summarize.write_csv(output / "inference.csv", inference)
        summarize.write_csv(output / "inference_trials.csv", records)
        train.atomic_json(output / "protocol.json", metadata)
        plot(training, inference, output)
        output.rename(args.output_dir)
    print(f"Saved matched training costs and inference latency to {args.output_dir}")


if __name__ == "__main__":
    main()
