"""Small, strict JSON experiment configuration (no hidden training defaults)."""

import json
import math
from pathlib import Path


REQUIRED = {
    "protocol_version", "dataset_seed", "sizes", "seeds", "val_size", "epochs",
    "batch_size", "eval_batch_size", "learning_rate", "weight_decay", "channels",
    "cpu_threads",
}


def validate_config(config):
    if not isinstance(config, dict) or set(config) != REQUIRED:
        raise ValueError(f"Configuration must contain exactly {sorted(REQUIRED)}")
    if not isinstance(config["protocol_version"], str) or not config["protocol_version"]:
        raise ValueError("protocol_version must be a nonempty string")
    for key in ("dataset_seed", "val_size", "epochs", "batch_size", "eval_batch_size", "cpu_threads"):
        value = config[key]
        if type(value) is not int or value < (0 if key == "dataset_seed" else 1):
            raise ValueError(f"{key} has an invalid integer value")
    if config["val_size"] % 10:
        raise ValueError("val_size must be divisible by the ten classes")
    for key in ("sizes", "seeds", "channels"):
        values = config[key]
        lower = 0 if key == "seeds" else 1
        if not isinstance(values, list) or not values or any(type(v) is not int or v < lower for v in values):
            raise ValueError(f"{key} must be a nonempty integer list")
        if key != "channels" and len(set(values)) != len(values):
            raise ValueError(f"{key} contains duplicates")
    if config["sizes"] != sorted(config["sizes"]) or any(n % 10 for n in config["sizes"]):
        raise ValueError("sizes must be ascending and divisible by ten")
    if max(config["sizes"]) + config["val_size"] > 60000:
        raise ValueError("Requested training/validation budget exceeds Fashion-MNIST")
    if len(config["channels"]) != 3:
        raise ValueError("Exactly three convolutional blocks are required")
    for key in ("learning_rate", "weight_decay"):
        value = config[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    return config


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))
