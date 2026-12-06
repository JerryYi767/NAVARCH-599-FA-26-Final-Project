# When Does Rotation Equivariance Help?

NAVARCH 599 final project: a controlled comparison between an ordinary CNN (A), the same CNN with C4 rotation augmentation (B), and a C4-equivariant CNN (C) on Fashion-MNIST.

Fan Yi contributed the split, baselines and common trainer. Black-CJ contributed the [C4 classifier and numerical checks](docs/C4.md), the matched computational cost study and the C–B analysis. [Combined results](results/combined/README.md) and [cost measurements](results/cost/) use a new run of all three models on one GPU. The [original A/B archive](results/baselines/README.md) is preserved at its original source revision `9b39557`.

## Quick start

Use Python 3.12 and a fresh virtual environment. The tested baseline stack is PyTorch 2.7.1, NumPy 2.2.6 and Matplotlib 3.10.3. Neither torchvision nor escnn is required for A/B. On Windows PowerShell:

```powershell
git clone https://github.com/JerryYi767/NAVARCH-599-FA-26-Final-Project.git
cd NAVARCH-599-FA-26-Final-Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m rotation_project prepare
```

For a CPU-only machine, replace `cu128` with `cpu` and use `--device cpu` below. On Linux, activate the environment with `source .venv/bin/activate`. Select a compatible PyTorch wheel using the [official version instructions](https://pytorch.org/get-started/previous-versions/). Deterministic reruns are targeted on the recorded hardware/software stack; cross-platform bitwise equality is not guaranteed.

`prepare` downloads approximately 31 MB of official compressed data, verifies checksums, and checks/reuses the committed split indices. Raw data stays in ignored `data/`.

## Install C dependencies

The reference environment used 64-bit CPython 3.12.10 on Windows. Complete the quick start, then run these commands in that same virtual environment. The build uses a short, disposable path inside the ignored data directory. Use a fresh build directory if it already exists.

```powershell
python -m pip install -r requirements-c4.txt
New-Item -ItemType Directory data/build -ErrorAction Stop | Out-Null
Push-Location data/build
git clone https://github.com/AMLab-Amsterdam/lie_learn.git lie_learn
git -C lie_learn checkout edf012f5f60af320175d2e6269db78b984b5bfc3
python -m pip download --no-deps -d build-tools Cython==3.0.12 ziglang==0.13.0 wheel==0.45.1
python -m pip download --no-deps -d wheels numpy==2.2.6 scipy==1.15.3
python -B ../../scripts/build_lie_windows.py
python -m pip install --no-deps wheels/lie_learn-0.0.2-cp312-cp312-win_amd64.whl escnn==1.0.11
Pop-Location
python -m unittest discover -s tests -v
```

The build script compiles the four lie-learn extensions with Cython and Zig and adapts obsolete NumPy and Python imports in a staging directory. On Linux with a C compiler, install the same lie-learn Git revision from source. The Windows build is the tested path. The escnn wheel declares `py3nj` for SO(3) and warns when it is absent. This C4-only setup uses escnn's built-in fallback, records the absence in each C run and reports the expected missing dependency under `pip check`. Installing py3nj changes the recorded dependency set.

## Smoke test, then full reproduction

```bash
# Two epochs only, isolated from formal results; not report evidence.
python scripts/verify_symmetry.py --device cuda --output runs/initial.json
python -m rotation_project train --method c4 --size 1000 --seed 0 --config configs/smoke.json --runs-dir runs/smoke --device cuda

# Three sizes, three seeds, three methods, 30 epochs each.
python -m rotation_project sweep --methods cnn cnn_aug c4 --device cuda --resume

# Validate the complete matrix, archive selected checkpoints and regenerate tables/figures.
python scripts/summarize.py --runs-dir runs --methods cnn cnn_aug c4 --output-dir results/reproduced --archive
python scripts/verify_symmetry.py --device cuda --run-dir results/reproduced/runs/c4/n20000/seed0 --output runs/trained.json
python scripts/plot_action.py --run-dir results/reproduced/runs/c4/n20000/seed0 --output runs/c4_action
python scripts/benchmark.py --results-dir results/reproduced --output-dir results/reproduced-cost --device cuda
```

`--resume` skips complete matching runs and resumes interrupted runs from a fully saved `last.pt`. A configuration, split or execution-source mismatch is rejected. Resuming an interrupted run additionally requires the recorded hardware/software environment. If interruption occurs before the first `last.pt` is committed but after other artifacts appear, the program refuses recovery: preserve that partial directory and use a new `--runs-dir`. A failed or killed run is never counted as complete. If a forcibly killed process leaves `.run.lock`, verify that process is no longer running before removing only that stale lock. Existing runs are never silently overwritten.

Summary export requires a **new** output directory (default `results/reproduced`), checks archive inputs first, and publishes the directory only after the export is complete. A repeat export to an existing destination is refused; choose a new name. Raw per-run timing and environment metadata remain in `per_run.csv`; summary tables aggregate accuracy/agreement only, because logs from different hardware are not a common cost benchmark.

Freeze the Python package and dependencies before launching a sweep. C records escnn and dependency versions in the run identity. Resume, re-evaluation and combined summary reject version drift. The shared trainer gained dependency checks, which changed its source hash. Reproduce the historical A/B archive from `9b39557` and use this checkout for the 27-run comparison. An A/B-only run still works with the quick start alone and `--methods cnn cnn_aug`.

The formal protocol is [documented here](docs/PROTOCOL.md). One epoch evaluates the full 6,000-image validation set under four rotations; selected checkpoints are based solely on mean validation accuracy. Test results do not select checkpoints. The result matrix must be complete before the summary script will produce a report.

## Check a published checkpoint without retraining

```bash
python -m rotation_project evaluate --run-dir results/combined/runs/c4/n20000/seed0 --device cuda
```

This reads `config.json` and `best.pt`, verifies configuration/source identity, and evaluates all 10,000 test images at all four C4 rotations. Download the dataset with `prepare` first. The command prints metrics without changing the archived run. It does not need `last.pt`.

## Repository map

| Path | Purpose |
|---|---|
| `configs/protocol.json` | Frozen formal experiment configuration |
| `configs/smoke.json` | Separate two-epoch smoke configuration |
| `rotation_project/data.py` | Verified IDX data and fixed balanced nested splits |
| `rotation_project/models.py` | Identical A/B architecture and C plugin contract |
| `rotation_project/train.py` | Shared training, validation selection, checkpointing, resume |
| `rotation_project/metrics.py` | Exact quarter turns and common evaluation |
| `splits/splits.json` | Reusable source-image indices and split hash |
| `tests/` | Offline scientific and training regression checks |
| `scripts/summarize.py` | Complete-matrix validation, seed statistics, paired differences, figures |
| `results/baselines/` | Actual baseline artifacts and SHA256 manifest |
| `docs/HANDOFF_ZH.md` | Original allocation and acceptance criteria |
| `rotation_project/equivariant.py` | Regular fields, discrete rotation weight sharing and invariant readout |
| `scripts/verify_symmetry.py` | Independent feature and logit checks, plus a backward pass |
| `scripts/benchmark.py` | Matched training times and synchronized inference trials |
| `report/` | IEEE paper components and bibliography |

## Interpretation and reporting

C4 accuracy is the average accuracy across four rotated presentations, not an ensemble of four logits. Rotation agreement measures identical predicted classes, not correctness or a mathematical proof. Error bars use sample standard deviation over three training seeds with the same split. See [metric definitions and limitations](docs/PROTOCOL.md).

See [report integration](report/README.md) for the IEEE LaTeX draft and its source files. Code and documentation were developed with AI assistance. Group members should review, understand and verify what they submit and follow the course's AI-use rules.
