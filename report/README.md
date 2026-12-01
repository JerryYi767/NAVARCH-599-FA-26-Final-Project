# Report integration

`fan_sections.tex` is Fan's data, baseline methods, evaluation and recorded A/B results component. It is not a complete submission or an IEEE template. Insert it into the course-provided IEEE conference LaTeX template after the shared introduction/related work. Add the classmate's C method, symmetry checks, results and common cost analysis; then rewrite the final discussion jointly.

From a main file at repository root, include `\input{report/fan_sections}`. The component uses `booktabs`, `graphicx`, and `url` (or `hyperref`), plus the `xiao2017fashion` bibliography key in `references.bib`. Merge bibliography entries with the group's bibliography and use the template's bibliography style. The optional full-width figure is commented out; choose figures/tables that fit the shared four-page body limit.

Numbers come from `results/baselines/summary.csv`, not smoke tests. Regenerate and recheck the text if experiments change. The exact course IEEE template link and full report deadline were not supplied with the task; this component has not been compiled inside that template or checked against its final page layout.

Do not remove the current limitation that C has not yet been implemented/evaluated until actual C records are available. Baseline logs contain cold-start effects and do not replace the classmate's standardized timing study.
