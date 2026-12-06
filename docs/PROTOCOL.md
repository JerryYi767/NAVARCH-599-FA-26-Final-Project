# Frozen baseline protocol

This document records the original experimental design at `9b39557`.
See [model C and timing](C4.md) for the implementation of the planned extension.

This is a controlled Fashion-MNIST experiment for NAVARCH 599. The question is whether architectural C4 rotation equivariance offers benefits beyond ordinary rotation augmentation, especially with limited training data. The baseline release implements A and B. The classmate supplies C; A/B alone cannot answer the architectural-equivariance question.

## Methods

| Method identifier | Architecture | Training augmentation | Owner |
|---|---|---|---|
| `cnn` (A) | Three ordinary convolution blocks | None | Fan Yi |
| `cnn_aug` (B) | Exactly the same architecture as A | Independent uniform C4 rotation per image presentation | Fan Yi |
| `c4` (C) | Three C4-equivariant feature blocks, orientation/spatial invariant readout | None | Classmate; not implemented in this release |

A/B have 3x3 convolutions, padding 1, widths 16/32/64, ReLU after each convolution, 2x2 max pooling after blocks 1 and 2, global spatial averaging after block 3, and a 64-to-10 linear classifier. There is no batch normalization or dropout. Model C must match the number of feature blocks and trainable parameter count within 10%; equal parameter counts are not equal computation. No implementation should silently substitute A for C.

## Data, split and randomness

- Official Fashion-MNIST: 60,000 training and 10,000 test grayscale images, 28x28, ten classes. Source gzip files are checked against published MD5 checksums before parsing.
- Dataset seed 599 fixes a stratified validation set of 6,000 images, 600 per class. The remaining pool supplies nested, class-balanced training subsets of 1,000, 5,000 and 20,000 images, excluding validation. Indices are saved in `splits/splits.json`.
- All methods and seeds use those exact indices. Split identity is recorded in every run. Splitting happens before rotation; rotated versions of one image cannot cross splits.
- Training seeds are 0, 1 and 2. These repeat initialization and stochastic training, not independently sampled train/validation splits. Report uncertainty accordingly.
- A and B start from identical weights at each seed. Data-order and augmentation random generators are separate, preserving the same source-image order across A/B.
- Normalize each pixel as `(pixel / 255 - 0.5) / 0.5`; no validation/test statistics are fitted. Quarter turns are exact pixel permutations, with no interpolation or cropping. Clothing labels are treated as invariant under C4 as an experimental assumption.

## Optimization and model selection

Adam, learning rate 0.001, weight decay 0, batch size 128, 30 epochs, float32, no scheduler or early stopping. All samples, including the final incomplete batch, are used. No hyperparameter is selected using test accuracy. Each epoch evaluates the full validation set at 0, 90, 180 and 270 degrees. Select the checkpoint with the highest mean of these four accuracies; ties retain the earliest checkpoint. The selected checkpoint is then evaluated on the official test set.

The configuration was chosen as a small common baseline before inspecting formal test results. It is not a claim that these hyperparameters are optimal for every architecture. Before classmate C formal runs, verify its parameter/depth constraints and numerical symmetry using validation/synthetic inputs. Any necessary protocol revision must be versioned and applied to all methods; do not tune C against the published test table.

## Metrics

For image i and rotation k, let `p[i,k]` be the argmax class and `y[i]` its label.

- **Upright accuracy:** fraction `p[i,0] == y[i]`.
- **C4 accuracy:** fraction correct over all 4N rotated presentations, equivalent to the mean of four per-angle accuracies. This is NOT test-time logit averaging or an ensemble prediction.
- **Rotation agreement:** fraction of images with `p[i,0] == p[i,1] == p[i,2] == p[i,3]`. A consistently wrong model can score 100%, so agreement must accompany accuracy. Agreement does not prove feature equivariance.
- **C4 cross entropy:** mean loss over the same 4N presentations.
- Report mean and sample standard deviation (`ddof=1`) across the three seeds, with accuracy converted to percentage points for display. Three seeds are a small descriptive sample; do not claim statistical significance from these tables alone.
- Record training and validation durations on the same hardware. The classmate owns the final standardized latency/cost comparison across A/B/C, with warm-up, synchronization and batch size stated. End-to-end run time and training-only time are different quantities.
- `training_seconds` is the sum of epoch training and validation, excluding data loading, checkpoint writes and test evaluation. `checkpoint_io_seconds` is advisory: an interrupted/resumed run can omit the final checkpoint write duration immediately preceding interruption. A cold first epoch can include backend initialization; these logs are audit records, not a standardized latency benchmark.
- The summary CSV aggregates accuracy/agreement only. Per-run timing keeps the full recorded environment in an `environment_json` column; comparing computational costs still requires a separate same-hardware measurement protocol.

## Scope and reproducibility

There are 18 baseline runs and 9 future C runs. The optional 45-degree stress test is outside the core release; C4 guarantees do not extend to 45 degrees. Conclusions apply only to this dataset, rotation assumption, architecture family and protocol.

Seeds and deterministic settings limit variation on the tested platform, but do not promise bitwise equality across hardware, PyTorch versions or operating systems. Keep environment metadata and source/split/config hashes with results. Raw dataset files are downloaded, not redistributed here.

## Primary references

1. Cohen and Welling, [Group Equivariant Convolutional Networks](https://proceedings.mlr.press/v48/cohenc16.html), ICML 2016.
2. Xiao, Rasul and Vollgraf, [Fashion-MNIST](https://arxiv.org/abs/1708.07747), 2017; [official dataset](https://github.com/zalandoresearch/fashion-mnist).
3. [PyTorch reproducibility notes for 2.7](https://docs.pytorch.org/docs/2.7/notes/randomness.html).
4. [escnn source](https://github.com/QUVA-Lab/escnn) and [convolution implementation notes](https://quva-lab.github.io/escnn/api/conv_notes.html).
