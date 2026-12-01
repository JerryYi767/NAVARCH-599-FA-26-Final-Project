"""Verified Fashion-MNIST IDX data and shared, leakage-free split indices."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import urllib.request

import numpy as np
import torch


FASHION_FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def _digest_file(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(path: Path) -> None:
    expected = FASHION_FILES[path.name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file {path}; run the prepare command first.")
    if _digest_file(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}; preserve/re-download the corrupted file explicitly.")


def download_fashion(data_dir: str | Path) -> None:
    """Download official gzip IDX files; refuse to reuse corrupt cached files."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected in FASHION_FILES.items():
        target = raw_dir / filename
        if target.exists():
            _verify_file(target)
            continue
        fd, temporary = tempfile.mkstemp(prefix=filename + ".", suffix=".tmp", dir=raw_dir)
        try:
            with os.fdopen(fd, "wb") as output, urllib.request.urlopen(FASHION_URL + filename, timeout=60) as source:
                shutil.copyfileobj(source, output)
                output.flush()
                os.fsync(output.fileno())
            if _digest_file(Path(temporary)) != expected:
                raise ValueError(f"Downloaded checksum mismatch for {filename}")
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def _read_idx(path: Path, image: bool, expected_count: int) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        payload = handle.read()
    header_size = 16 if image else 8
    if len(payload) < header_size:
        raise ValueError(f"Truncated IDX header: {path}")
    magic, count = struct.unpack(">II", payload[:8])
    if magic != (2051 if image else 2049) or count != expected_count:
        raise ValueError(f"Invalid IDX magic/count: {path}")
    if image:
        if struct.unpack(">II", payload[8:16]) != (28, 28):
            raise ValueError(f"Expected 28 x 28 images: {path}")
        expected_bytes = header_size + count * 28 * 28
        shape = (count, 1, 28, 28)
    else:
        expected_bytes, shape = header_size + count, (count,)
    if len(payload) != expected_bytes:
        raise ValueError(f"IDX payload length mismatch: {path}")
    values = np.frombuffer(payload, dtype=np.uint8, offset=header_size).reshape(shape).copy()
    if not image and (values > 9).any():
        raise ValueError(f"Labels must be in 0..9: {path}")
    return values


def load_raw(data_dir: str | Path, train: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return verified uint8 [N,1,28,28] images and int64 [N] labels."""
    prefix, count = ("train", 60000) if train else ("t10k", 10000)
    raw_dir = Path(data_dir) / "raw"
    images = raw_dir / f"{prefix}-images-idx3-ubyte.gz"
    labels = raw_dir / f"{prefix}-labels-idx1-ubyte.gz"
    _verify_file(images)
    _verify_file(labels)
    x = torch.from_numpy(_read_idx(images, True, count))
    y = torch.from_numpy(_read_idx(labels, False, count)).long()
    return x, y


def normalize_images(images: torch.Tensor) -> torch.Tensor:
    """Map raw uint8 intensities to [-1,1] using fixed mean/std 0.5/0.5."""
    if images.dtype != torch.uint8:
        raise ValueError("normalize_images expects raw uint8 pixels")
    return images.to(dtype=torch.float32).div(255.0).sub(0.5).div(0.5)


def _labels_array(labels) -> np.ndarray:
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or labels.size == 0:
        raise ValueError("labels must be a nonempty 1D integer array")
    if not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("labels must contain exactly the ten classes 0..9")
    return labels.astype("<i8", copy=False)


def _labels_hash(labels: np.ndarray) -> str:
    return hashlib.sha256(labels.astype("<i8", copy=False).tobytes()).hexdigest()


def _split_hash(manifest: dict) -> str:
    content = {key: value for key, value in manifest.items() if key != "split_sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _check_request(sizes: list[int], val_size: int, seed: int) -> None:
    if not isinstance(sizes, list) or not sizes or any(type(n) is not int or n <= 0 or n % 10 for n in sizes):
        raise ValueError("sizes must be positive multiples of ten")
    if len(set(sizes)) != len(sizes) or sizes != sorted(sizes):
        raise ValueError("sizes must be unique and strictly increasing")
    if type(val_size) is not int or val_size <= 0 or val_size % 10:
        raise ValueError("val_size must be a positive multiple of ten")
    if type(seed) is not int or seed < 0:
        raise ValueError("dataset_seed must be a nonnegative integer")


def make_splits(labels, sizes: list[int], val_size: int, seed: int) -> dict:
    """Split source images before rotation, with balanced nested train subsets."""
    y = _labels_array(labels)
    _check_request(sizes, val_size, seed)
    rng = np.random.default_rng(seed)
    validation, candidates = [], []
    per_val, per_max = val_size // 10, max(sizes) // 10
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(y == cls))
        if len(indices) < per_val + per_max:
            raise ValueError(f"Class {cls} has too few images for validation and the largest training subset")
        validation.extend(indices[:per_val].tolist())
        candidates.append(indices[per_val:])
    result = {
        "version": 1, "seed": seed, "sizes": list(sizes), "val_size": val_size,
        "labels_sha256": _labels_hash(y), "validation": validation,
        "train": {str(n): np.concatenate([pool[:n // 10] for pool in candidates]).tolist() for n in sizes},
    }
    result["split_sha256"] = _split_hash(result)
    validate_splits(result, y, sizes, val_size, seed)
    return result


def validate_splits(manifest: dict, labels, sizes: list[int], val_size: int, seed: int) -> None:
    """Reject modified, unbalanced, overlapping, mismatched or non-nested splits."""
    y = _labels_array(labels)
    _check_request(sizes, val_size, seed)
    if manifest.get("version") != 1 or manifest.get("seed") != seed or manifest.get("sizes") != sizes or manifest.get("val_size") != val_size:
        raise ValueError("Split manifest protocol mismatch")
    if manifest.get("labels_sha256") != _labels_hash(y) or manifest.get("split_sha256") != _split_hash(manifest):
        raise ValueError("Split manifest labels/hash mismatch")

    def checked(indices, count):
        if not isinstance(indices, list) or len(indices) != count or any(type(i) is not int or not 0 <= i < len(y) for i in indices):
            raise ValueError("Invalid split index/length")
        selected = set(indices)
        if len(selected) != count or not np.array_equal(np.bincount(y[indices], minlength=10), np.full(10, count // 10)):
            raise ValueError("Duplicate or unbalanced split indices")
        return selected

    validation = checked(manifest.get("validation"), val_size)
    training = manifest.get("train")
    if not isinstance(training, dict) or set(training) != {str(n) for n in sizes}:
        raise ValueError("Split manifest training sizes mismatch")
    previous = set()
    for size in sizes:
        current = checked(training[str(size)], size)
        if current & validation or not previous <= current:
            raise ValueError("Training/validation overlap or non-nested training subsets")
        previous = current


def prepare_splits(data_dir: str | Path, splits_dir: str | Path, config: dict, download: bool = True) -> dict:
    """Persist one shared manifest, or verify an existing manifest without changing it."""
    if download:
        download_fashion(data_dir)
    _, labels = load_raw(data_dir, train=True)
    request = (config["sizes"], config["val_size"], config["dataset_seed"])
    directory = Path(splits_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "splits.json"
    if target.exists():
        result = json.loads(target.read_text(encoding="utf-8"))
        validate_splits(result, labels, *request)
        return result
    result = make_splits(labels, *request)
    fd, temporary = tempfile.mkstemp(prefix="splits.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # A portable exclusive lock protects the atomic publication on Windows too.
        lock = directory / ".splits.lock"
        try:
            lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError as exc:
            raise RuntimeError("Another preparation holds .splits.lock; retry after it finishes") from exc
        os.close(lock_fd)
        try:
            if target.exists():
                result = json.loads(target.read_text(encoding="utf-8"))
                validate_splits(result, labels, *request)
            else:
                os.replace(temporary, target)
        finally:
            lock.unlink(missing_ok=True)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return result
