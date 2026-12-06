# Validation evidence

This page preserves Fan Yi's original baseline checks at `9b39557`. For the
three-method reproduction, see [C4](C4.md) and the [combined run archive](../results/combined/README.md).

Baseline run date: December 1, 2026 (America/New_York).

## Checks performed by the integrating session

- 53 offline tests passed, exit 0, 2.688 seconds. They cover data integrity/split invariants, exact rotations, known-answer metrics, shared A/B initialization and order, real CPU backpropagation, validation-only checkpoint selection, interruption/resume equivalence, full-matrix summary validation, sample standard deviations, paired differences, report column labels, multi-file C source identity, completion races, and safe archive publication.
- Two regression checks were observed failing with the earlier behavior and passing after correction: floating-point rotation-average ties and swapped report-table metric columns.
- A real-data CUDA smoke ran two epochs in a separate output directory before formal training. Its numbers are excluded from report results.
- All 18 final formal A/B runs completed with exit 0, each with 30 epochs. The final sweep ran from 00:31:10 to 00:33:27 EST after source-identity/resume changes. Accuracy and agreement summaries exactly matched the earlier sweep. This wall duration includes loading and other overhead, and is not a standardized speed comparison.
- Reloaded all 18 archived selected checkpoints and evaluated every official test image at all four rotations again. Accuracy, agreement, per-angle and per-class metrics matched the recorded values exactly; cross-entropy matched within 1e-7. Selected epoch matched the earliest maximum in each validation history.
- SHA256 manifest checked for all 80 archived result files, including exact bytes exported from the Git index after final regeneration. Figures were visually inspected; regenerated tables were checked against the CSV source. `SHA256SUMS.json` records the final artifact hashes.
- Python compilation and `git diff --check` passed. Common source files use LF line endings to preserve recorded source hashes across checkouts.

## Recorded environment and identity

- Python 3.12.10; PyTorch 2.7.1+cu128; NumPy 2.2.6; Matplotlib 3.10.3.
- Windows 11; NVIDIA GeForce RTX 5070 Ti; CUDA runtime 12.8; cuDNN 90701.
- Float32; deterministic algorithms enabled; cuDNN benchmarking and TF32 disabled; four CPU threads.
- Baseline parameters: 23,946 per model.
- Protocol hash: `6ea1afc47b077f59e4690996481c7f8488ad64b68e8061a9a0c9b9216e9ef06a`.
- Split hash: `5b630eae37f506784678e0a65df595a2adfea3fd6ff6f9576a3efd355b555df7`.
- Execution-source hash: `ab1ec324af024d23c5d9ab9e024ca1df84df4dd10bd80852409113f2163a7bb6`.

## Review findings and retained limit

A fresh read-only CLI review identified five issues. Four were corrected: archive publication now refuses existing destinations and publishes only a complete export; C source identity includes nested local helpers; raw timing retains environment metadata without cross-hardware timing averages; completed runs are checked again after acquiring their lock. The source-identity and completion-race regressions were observed failing before the fixes and passing afterward. Seven export/metadata tests exercise the actual publication and CSV paths.

One Low-severity limit is retained: interruption between the first selected checkpoint and the first complete `last.pt` can prevent resume. The run fails explicitly and preserves its partial files; use a new run directory as documented in the README and handoff. Revisit if this interruption pattern is encountered in practice. No partial run is included in the results.

A second fresh review identified three additional limits. Source files must remain frozen during a running process: live edits can disagree with Python's cached modules, a behavior already present before the review changes. C-specific dependency version capture/checks are an explicit remaining part of the unimplemented C integration. A failed file copy must not be followed by report export; the handoff now stops on copy errors and verifies imported files against the original archive manifest. These do not invalidate the delivered A/B records, whose frozen source, environment, archived bytes, and actual checkpoint evaluations were independently checked. Revisit the C limits before accepting any C results and the import limit if adding an automated result-ingestion workflow.

## Limits

Model C, escnn integration, C symmetry tests, and the final standardized three-method inference-cost comparison are the classmate's remaining work. The optional 45-degree test was not run. The LaTeX section component has not been compiled inside the course's IEEE template; the full shared paper and presentation remain to be assembled. No cross-hardware or cross-version bitwise reproducibility claim is made. There is no hosted CI or deployed application in this repository.
