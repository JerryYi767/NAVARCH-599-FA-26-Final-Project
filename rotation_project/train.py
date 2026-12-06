"""One trainer and checkpoint rule for every method, with strict resumability."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

# Must be set before creating a CUDA context for deterministic CUDA matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from .config import validate_config
from .data import load_raw, normalize_images, prepare_splits
from .metrics import evaluate, rotate_batch
from .models import build_model, num_parameters


def seed_everything(seed, cpu_threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def choose_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_hash(method):
    """Hash execution code bytes; C changes do not invalidate baseline records.

    All project-local C code, including nested helper modules, must live under
    rotation_project. C tracks every Python source there; contributors must
    also pin and document their additional installed dependencies.
    """
    directory = Path(__file__).parent
    names = ["config.py", "data.py", "models.py", "metrics.py", "train.py", "__main__.py"]
    if method == "c4":
        names = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*.py"))
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((directory / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def atomic_json(path, value):
    _atomic_bytes(Path(path), (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_checkpoint(path, value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    _atomic_bytes(Path(path), buffer.getvalue())


def _write_history(path, history):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    _atomic_bytes(Path(path), output.getvalue().encode("utf-8"))


def _cpu_state(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def environment(device):
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def train_epoch(model, images, labels, optimizer, batch_size,
                shuffle_generator, augmentation_generator, augment=False):
    if batch_size < 1 or len(images) != len(labels) or len(images) == 0:
        raise ValueError("Training requires nonempty matching data and positive batch_size")
    model.train()
    _sync(images.device)
    started = time.perf_counter()
    order = torch.randperm(len(images), generator=shuffle_generator)
    loss_sum = torch.zeros((), dtype=torch.float64, device=images.device)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for start in range(0, len(images), batch_size):
        indices = order[start:start + batch_size].to(images.device)
        x, y = images[indices], labels[indices]
        if augment:
            turns = torch.randint(4, (len(x),), generator=augmentation_generator)
            x = rotate_batch(x, turns)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if logits.shape != (len(x), 10):
            raise ValueError("Model must return [B,10] logits")
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach().double() * len(x)
        correct += logits.detach().argmax(1).eq(y).sum()
    _sync(images.device)
    return {"loss": loss_sum.item() / len(images), "accuracy": correct.item() / len(images),
            "seconds": time.perf_counter() - started}


def _rng_state(shuffle_generator, augmentation_generator):
    np_state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "shuffle": shuffle_generator.get_state(), "augmentation": augmentation_generator.get_state(),
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])],
    }


def _restore_rng(state, shuffle_generator, augmentation_generator):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    shuffle_generator.set_state(state["shuffle"].cpu())
    augmentation_generator.set_state(state["augmentation"].cpu())
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))


def _completed_result(run_dir, identity):
    """Validate an already published result without modifying its artifacts."""
    if not (run_dir / "metrics.json").exists():
        return None
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if result.get("status") != "complete" or any(result.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Completed metrics identity is inconsistent: {run_dir}")
    if not (run_dir / "best.pt").is_file() or not (run_dir / "history.csv").is_file():
        raise ValueError(f"Completed run is missing checkpoint/history: {run_dir}")
    print(f"SKIP completed {run_dir}", flush=True)
    return result


def run_training(config, method, size, seed, data_dir="data", splits_dir="splits",
                 runs_dir="runs", device="auto", resume=False):
    validate_config(config)
    if size not in config["sizes"] or seed not in config["seeds"]:
        raise ValueError("Run size and seed must be listed in the supplied protocol")
    selected_device = choose_device(device)
    seed_everything(seed, config["cpu_threads"])
    # Build first: a missing C plugin must fail before creating a run directory.
    model = build_model(method, config).to(selected_device)
    manifest = prepare_splits(data_dir, splits_dir, config, download=False)
    identity = {
        "method": method, "size": size, "seed": seed,
        "protocol_version": config["protocol_version"], "config_sha256": _json_hash(config),
        "split_sha256": manifest["split_sha256"], "source_sha256": source_hash(method),
    }
    if method == "c4":
        from .c4_environment import dependency_versions
        identity["c4_dependencies"] = dependency_versions()
    run_dir = Path(runs_dir) / method / f"n{size}" / f"seed{seed}"
    record = {"identity": identity, "protocol": config}
    already_exists = run_dir.exists()
    if already_exists:
        if not resume:
            raise FileExistsError(f"Refusing to overwrite {run_dir}; use --resume for a matching run")
        stored = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if stored != record:
            raise ValueError(f"Run configuration, split, or source differs: {run_dir}")
        result = _completed_result(run_dir, identity)
        if result is not None:
            return result
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(run_dir / "config.json", record)

    lock = run_dir / ".run.lock"
    try:
        lock_handle = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f"Run is locked: {run_dir}. If a process was killed, verify it has stopped before removing .run.lock.") from exc
    with os.fdopen(lock_handle, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "host": platform.node()}))
    try:
        # Another process can complete after the initial check and release its
        # lock before this process acquires it. Its completed run stays intact.
        result = _completed_result(run_dir, identity)
        if result is not None:
            return result
        return _execute_run(config, method, size, seed, data_dir, run_dir, selected_device,
                            model, manifest, identity, resume)
    except BaseException as exc:
        atomic_json(run_dir / "failure.json", {"type": type(exc).__name__, "message": str(exc), "identity": identity})
        raise
    finally:
        lock.unlink(missing_ok=True)


def _execute_run(config, method, size, seed, data_dir, run_dir, device,
                 model, manifest, identity, resume):
    all_images, all_labels = load_raw(data_dir, train=True)
    train_indices = torch.tensor(manifest["train"][str(size)], dtype=torch.long)
    val_indices = torch.tensor(manifest["validation"], dtype=torch.long)
    images = normalize_images(all_images[train_indices]).to(device)
    labels = all_labels[train_indices].to(device)
    val_images = normalize_images(all_images[val_indices]).to(device)
    val_labels = all_labels[val_indices].to(device)
    del all_images, all_labels
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    shuffle_generator = torch.Generator().manual_seed(seed + 100000)
    augmentation_generator = torch.Generator().manual_seed(seed + 200000)
    history, best_score, best_epoch, checkpoint_io_seconds = [], -1.0, 0, 0.0
    start_epoch = 1
    current_environment = environment(device)
    if resume and (run_dir / "last.pt").is_file():
        checkpoint = torch.load(run_dir / "last.pt", map_location=device, weights_only=True)
        if checkpoint["identity"] != identity or checkpoint["environment"] != current_environment:
            raise ValueError("Resume requires identical execution code, protocol, splits and hardware/software environment")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        _restore_rng(checkpoint["rng"], shuffle_generator, augmentation_generator)
        history = checkpoint["history"]
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        checkpoint_io_seconds = checkpoint.get("checkpoint_io_seconds", 0.0)
        start_epoch = checkpoint["epoch"] + 1
    elif resume and ((run_dir / "best.pt").exists() or (run_dir / "history.csv").exists()):
        raise ValueError("Partial run has artifacts but no last.pt; preserve it and use a new runs directory")
    for epoch in range(start_epoch, config["epochs"] + 1):
        trained = train_epoch(model, images, labels, optimizer, config["batch_size"],
                              shuffle_generator, augmentation_generator, augment=method == "cnn_aug")
        _sync(device)
        started = time.perf_counter()
        validated = evaluate(model, val_images, val_labels, config["eval_batch_size"])
        _sync(device)
        validation_seconds = time.perf_counter() - started
        history.append({"epoch": epoch, "train_loss": trained["loss"], "train_accuracy": trained["accuracy"],
                        "validation_c4_accuracy": validated["c4_accuracy"], "validation_upright_accuracy": validated["upright_accuracy"],
                        "validation_c4_loss": validated["c4_loss"], "train_seconds": trained["seconds"],
                        "validation_seconds": validation_seconds})
        started = time.perf_counter()
        if validated["c4_accuracy"] > best_score:
            best_score, best_epoch = validated["c4_accuracy"], epoch
            _save_checkpoint(run_dir / "best.pt", {"identity": identity, "model": _cpu_state(model),
                             "epoch": best_epoch, "validation_c4_accuracy": best_score})
        _write_history(run_dir / "history.csv", history)
        checkpoint_io_seconds += time.perf_counter() - started
        started = time.perf_counter()
        _save_checkpoint(run_dir / "last.pt", {
            "identity": identity, "environment": current_environment, "epoch": epoch,
            "model": _cpu_state(model), "optimizer": optimizer.state_dict(),
            "rng": _rng_state(shuffle_generator, augmentation_generator),
            "history": history, "best_score": best_score, "best_epoch": best_epoch,
            "checkpoint_io_seconds": checkpoint_io_seconds,
        })
        checkpoint_io_seconds += time.perf_counter() - started
        print(f"{method} n={size} seed={seed} epoch={epoch}/{config['epochs']} "
              f"train={trained['accuracy']:.4f} val_C4={validated['c4_accuracy']:.4f} "
              f"seconds={trained['seconds'] + validation_seconds:.2f}", flush=True)
    selected = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if selected["identity"] != identity or selected["epoch"] != best_epoch:
        raise ValueError("Selected checkpoint identity/epoch mismatch")
    model.load_state_dict(selected["model"])
    # The official test set is only loaded after all checkpoint selection is done.
    test_images, test_labels = load_raw(data_dir, train=False)
    test_images, test_labels = normalize_images(test_images).to(device), test_labels.to(device)
    _sync(device)
    started = time.perf_counter()
    result = evaluate(model, test_images, test_labels, config["eval_batch_size"])
    _sync(device)
    test_seconds = time.perf_counter() - started
    train_seconds = sum(row["train_seconds"] for row in history)
    validation_seconds = sum(row["validation_seconds"] for row in history)
    result.update(identity)
    result.update({"schema_version": 1, "status": "complete", "parameter_count": num_parameters(model),
                   "best_epoch": best_epoch, "best_validation_c4_accuracy": best_score,
                   "epochs_completed": len(history), "train_seconds": train_seconds,
                   "validation_seconds": validation_seconds, "training_seconds": train_seconds + validation_seconds,
                   "checkpoint_io_seconds": checkpoint_io_seconds, "test_seconds": test_seconds,
                   "environment": current_environment})
    _write_history(run_dir / "history.csv", history)
    atomic_json(run_dir / "metrics.json", result)
    print(f"COMPLETE {run_dir}: C4={result['c4_accuracy']:.4f} upright={result['upright_accuracy']:.4f}", flush=True)
    return result


def evaluate_run(run_dir, data_dir="data", device="auto"):
    """Read-only re-evaluation of a completed selected checkpoint."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config, identity = record["protocol"], record["identity"]
    validate_config(config)
    if identity["config_sha256"] != _json_hash(config) or identity["source_sha256"] != source_hash(identity["method"]):
        raise ValueError("Recorded configuration/execution source no longer matches")
    if identity["method"] == "c4":
        from .c4_environment import verify_dependencies
        verify_dependencies(identity)
    selected_device = choose_device(device)
    seed_everything(identity["seed"], config["cpu_threads"])
    model = build_model(identity["method"], config).to(selected_device)
    selected = torch.load(run_dir / "best.pt", map_location=selected_device, weights_only=True)
    if selected["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    model.load_state_dict(selected["model"])
    images, labels = load_raw(data_dir, train=False)
    return evaluate(model, normalize_images(images).to(selected_device), labels.to(selected_device), config["eval_batch_size"])
