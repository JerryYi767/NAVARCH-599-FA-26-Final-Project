"""Display the first validation boot and one regular feature across the orbit."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rotation_project import train
from rotation_project.config import load_config
from rotation_project.models import build_model
from scripts.verify_symmetry import load_selected, validation_batch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/combined/runs/c4/n20000/seed0"))
    parser.add_argument("--output", type=Path, default=Path("results/c4_action"))
    args = parser.parse_args()
    config = load_config("configs/protocol.json")
    train.seed_everything(0, config["cpu_threads"])
    images, indices, split = validation_batch("data", Path("splits"), config)
    # Two validation images per class, in label order. Ankle boots are class 9.
    turns = torch.stack([torch.rot90(images[18], k, (-2, -1)) for k in range(4)])
    model = build_model("c4", config)
    record = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    load_selected(model, args.run_dir, record["identity"], config, split)
    features = model.eval().feature_maps(turns)[0].unflatten(1, (-1, 4))
    # Identify the field that changes most across orientations on this one boot.
    field = features[0].var(dim=1).mean(dim=(-2, -1)).argmax().item()
    fixed = features[:, field, 0]
    shifted = features[torch.arange(4), field, torch.arange(4)]
    scale = features[:, field].max().item()
    fig, axes = plt.subplots(3, 4, figsize=(3.45, 2.28))
    for row, (values, label) in enumerate(((turns[:, 0], "Input"), (fixed, "Channel 0"),
                                           (shifted, "Channel k"))):
        for k, ax in enumerate(axes[row]):
            if row == 0:
                ax.set_title(f"{90*k}°", fontsize=8, pad=3)
            ax.imshow(values[k], interpolation="nearest", cmap="gray" if row == 0 else "viridis",
                      vmin=-1 if row == 0 else 0, vmax=1 if row == 0 else scale)
            ax.set_axis_off()
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=7.5)
    fig.subplots_adjust(left=0.19, right=0.995, top=0.90, bottom=0.005, wspace=0.03, hspace=0.05)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".pdf", ".png"):
        fig.savefig(args.output.with_suffix(extension), dpi=300)
    plt.close(fig)
    print(f"Validation index {indices[18]}, first block, regular field {field} (zero-based)")


if __name__ == "__main__":
    main()
