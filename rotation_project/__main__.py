"""CLI: prepare shared splits, train one run, run a sweep, or re-evaluate."""

import argparse
import json

from .config import load_config
from .data import prepare_splits
from .train import evaluate_run, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "sweep"):
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/protocol.json")
        command.add_argument("--data-dir", default="data")
        command.add_argument("--splits-dir", default="splits")
        if name != "prepare":
            command.add_argument("--runs-dir", default="runs")
            command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            command.add_argument("--resume", action="store_true")
        if name == "train":
            command.add_argument("--method", choices=("cnn", "cnn_aug", "c4"), required=True)
            command.add_argument("--size", type=int, required=True)
            command.add_argument("--seed", type=int, required=True)
        elif name == "sweep":
            command.add_argument("--methods", nargs="+", choices=("cnn", "cnn_aug", "c4"), default=["cnn", "cnn_aug"])
    command = sub.add_parser("evaluate")
    command.add_argument("--run-dir", required=True)
    command.add_argument("--data-dir", default="data")
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.command == "evaluate":
        print(json.dumps(evaluate_run(args.run_dir, args.data_dir, args.device), indent=2))
        return
    config = load_config(args.config)
    if args.command == "prepare":
        manifest = prepare_splits(args.data_dir, args.splits_dir, config)
        print(json.dumps({"split_sha256": manifest["split_sha256"], "sizes": manifest["sizes"], "val_size": manifest["val_size"]}, indent=2))
        return
    common = {"config": config, "data_dir": args.data_dir, "splits_dir": args.splits_dir,
              "runs_dir": args.runs_dir, "device": args.device, "resume": args.resume}
    if args.command == "train":
        run_training(method=args.method, size=args.size, seed=args.seed, **common)
    else:
        if len(set(args.methods)) != len(args.methods):
            parser.error("--methods cannot contain duplicates")
        for size in config["sizes"]:
            for seed in config["seeds"]:
                for method in args.methods:
                    run_training(method=method, size=size, seed=seed, **common)


if __name__ == "__main__":
    main()
