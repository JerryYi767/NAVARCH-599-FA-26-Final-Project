# When Does Rotation Equivariance Help?

NAVARCH 599 final project: a controlled comparison between an ordinary CNN (A), the same CNN with C4 rotation augmentation (B), and a C4-equivariant CNN (C) on Fashion-MNIST.

This release contains Fan Yi's A/B implementation and shared experiment pipeline. Model C and its numerical equivariance verification belong to the classmate. **No C result is claimed.** See [recorded baseline results](results/baselines/README.md) for actual experiment completion and [the Chinese handoff](docs/HANDOFF_ZH.md) for the next contributor's tasks.

## Quick start

Use Python 3.12 and a fresh virtual environment. The tested baseline stack is PyTorch 2.7.1, NumPy 2.2.6 and Matplotlib 3.10.3. Neither torchvision nor escnn is required for A/B. On Windows PowerShell:

```powershell
git clone https://github.com/JerryYi767/NAVARCH-599-FA-26-Final-Project.git
cd NAVARCH-599-FA-26-Final-Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rotation_project prepare
```

For a CPU-only machine, replace `cu128` with `cpu` and use `--device cpu` below. On Linux, activate the environment with `source .venv/bin/activate`. Select a compatible PyTorch wheel using the [official version instructions](https://pytorch.org/get-started/previous-versions/). Deterministic reruns are targeted on the recorded hardware/software stack; cross-platform bitwise equality is not guaranteed.

`prepare` downloads approximately 31 MB of official compressed data, verifies checksums, and checks/reuses the committed split indices. Raw data stays in ignored `data/`.

## Smoke test, then full reproduction

```bash
# Two epochs only, isolated from formal results; not report evidence.
python -m rotation_project train --method cnn_aug --size 1000 --seed 0 --config configs/smoke.json --runs-dir runs/smoke --device cuda

# All 18 A/B formal runs: three sizes, three seeds, two methods, 30 epochs each.
python -m rotation_project sweep --methods cnn cnn_aug --device cuda --resume

# Validate the complete matrix, archive selected checkpoints and regenerate tables/figures.
python scripts/summarize.py --runs-dir runs --output-dir results/reproduced --archive
```

`--resume` skips complete matching runs and resumes interrupted runs from a fully saved `last.pt`. A configuration, split or execution-source mismatch is rejected. Resuming an interrupted run additionally requires the recorded hardware/software environment. If interruption occurs before the first `last.pt` is committed but after other artifacts appear, the program refuses recovery: preserve that partial directory and use a new `--runs-dir`. A failed or killed run is never counted as complete. If a forcibly killed process leaves `.run.lock`, verify that process is no longer running before removing only that stale lock. Existing runs are never silently overwritten.

Summary export requires a **new** output directory (default `results/reproduced`), checks archive inputs first, and publishes the directory only after the export is complete. A repeat export to an existing destination is refused; choose a new name. Raw per-run timing and environment metadata remain in `per_run.csv`; summary tables aggregate accuracy/agreement only, because logs from different hardware are not a common cost benchmark.

Freeze source files and installed dependencies for the entire sweep; live editing is unsupported because Python caches imported modules. Automatic environment checks currently cover the recorded baseline stack. The C contributor must add version recording and consistency checks for escnn and its dependencies, as detailed in the handoff. When importing published runs, verify their files against the original SHA256 manifest and stop on any copy/checksum error; an export checksum alone does not establish that an input checkpoint is valid.

The formal protocol is [documented here](docs/PROTOCOL.md). One epoch evaluates the full 6,000-image validation set under four rotations; selected checkpoints are based solely on mean validation accuracy. Test results do not select checkpoints. The result matrix must be complete before the summary script will produce a report.

## Check a published checkpoint without retraining

```bash
python -m rotation_project evaluate --run-dir results/baselines/runs/cnn_aug/n1000/seed0 --device cuda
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
| `docs/HANDOFF_ZH.md` | Classmate's implementation/experiment checklist |
| `report/fan_sections.tex` | Fan's methods and baseline-results text for integration into the final paper |

## Adding C

Implement `rotation_project/equivariant.py:build_model(config)` returning an `nn.Module` with `convolutional_depth = 3`. Inputs are normalized ordinary tensors `[B,1,28,28]`; outputs are logits `[B,10]`. The factory checks parameter count against the 23,946-parameter baseline (within 10%). Add numerical feature-equivariance and output-invariance tests before formal runs. The absent plugin fails explicitly; it never uses an ordinary CNN under the C label.

```bash
python -m rotation_project sweep --methods c4 --device cuda --resume
python scripts/summarize.py --runs-dir runs --methods cnn cnn_aug c4 --output-dir results/combined --archive
```

The combined summary expects all 27 runs under one `runs` tree; copy the archived A/B run directories from `results/baselines/runs/` into your ignored `runs/` if you are only adding C. Do not modify the archived baseline evidence. Keep all local C helper code inside `rotation_project/`; C's identity hashes every Python file recursively in that package. A/B use a source hash independent of those extra C files; modifying the common trainer/data/model factory requires a versioned, consistently rerun experiment.

## Interpretation and reporting

C4 accuracy is the average accuracy across four rotated presentations, not an ensemble of four logits. Rotation agreement measures identical predicted classes, not correctness or a mathematical proof. Error bars use sample standard deviation over three training seeds with the same split. See [metric definitions and limitations](docs/PROTOCOL.md).

The course report is one shared IEEE-style LaTeX paper with a four-page body (references excluded), submitted with source files and this repository link. The included section text is a component for that report, not a claim that the complete three-method project is finished. Code and documentation were developed with AI assistance; group members should review, understand and verify what they submit and follow the course's AI-use rules.
