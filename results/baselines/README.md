# Recorded experiment results

18 complete runs; 30 epochs each; seeds [0, 1, 2].
Values are mean ± sample standard deviation across training seeds. Accuracy/agreement are percentages.

| Method | Train images | C4 accuracy | Upright accuracy | Rotation agreement |
|---|---:|---:|---:|---:|
| A: CNN | 1,000 | 32.57 ± 0.48 | 64.96 ± 1.43 | 6.42 ± 0.20 |
| A: CNN | 5,000 | 33.84 ± 0.73 | 74.13 ± 0.89 | 3.00 ± 1.34 |
| A: CNN | 20,000 | 35.04 ± 0.27 | 82.67 ± 0.97 | 1.29 ± 0.57 |
| B: CNN + C4 augmentation | 1,000 | 46.25 ± 1.91 | 47.42 ± 0.65 | 74.68 ± 1.29 |
| B: CNN + C4 augmentation | 5,000 | 62.82 ± 0.37 | 63.22 ± 0.36 | 80.35 ± 1.17 |
| B: CNN + C4 augmentation | 20,000 | 74.81 ± 1.00 | 74.61 ± 0.99 | 82.94 ± 1.59 |

Checkpoints are selected only by mean C4 validation accuracy. No test-time ensemble is used.
Seeds share a fixed data split; standard deviations do not measure split uncertainty.
Timing remains raw per-run audit data with environment metadata; no cross-machine timing aggregate is produced.
C4 model C is absent unless explicitly listed. A/B results do not establish an architectural equivariance benefit.

![Accuracy versus data](accuracy_vs_data.png)

![Rotation agreement](rotation_agreement.png)
