# Three-method report

Compile `main.tex` from the repository root with `latexmk -pdf main.tex` or
`tectonic main.tex`. The file uses the IEEEtran conference class. Replace
the author handle Black-CJ with the preferred submission name when the team
finalizes the paper.

The shared draft integrates the data and controls from Fan's original
`fan_sections.tex`. The historical file remains available with the original
two-method results. The new draft uses measurements from the same-device
rerun for all three models. The C contribution is split into
`c4_method.tex` and `c4_results.tex` for inclusion in a shared template.
Keep the bibliography and the figure paths relative to the repository root.

The numerical sources are `results/combined/summary.csv`,
`results/combined/paired_equivariance_differences.csv`, the per-run JSON files,
both symmetry reports and the tables under `results/cost/`. The figure
script uses the first class-9 validation image and the 20,000-image seed-0
checkpoint. Labels and error definitions are given in `docs/C4.md`.
