# Qwen3-VL4B neural fusion: completed

Fixed8epochs, seeds42/43, metric-weighted BCE and train-only standardization. Calibration500 only determines quality blending and thresholds; screen1021 is reused development. Zero and conditioned models have exactly matching initial parameter hashes.

| Arm | Seed | Score | Delta vs baseline | Delta vs zero |
|---|---:|---:|---:|---:|
| baseline | 42 | 13.325875 | +0.000000 | -0.342619 |
| zero | 42 | 13.668494 | +0.342619 | +0.000000 |
| conditioned | 42 | 13.428869 | +0.102994 | -0.239624 |
| standalone | 42 | 12.127941 | -1.197934 | -1.540553 |
| baseline | 43 | 13.619748 | +0.000000 | +0.306034 |
| zero | 43 | 13.313715 | -0.306034 | +0.000000 |
| conditioned | 43 | 13.286376 | -0.333373 | -0.027339 |
| standalone | 43 | 12.521108 | -1.098640 | -0.792606 |

Conditioned fusion does not improve its matched zero control on either seed. Abstract and set individually have positive F1 contributions against both controls on both seeds, a posthoc observation worth retaining but not evidence of production gain. Seeds share the same screen objects and are not independent replications. No candidate promoted and no test export.

Completed35.355s CPU2threads. All eight model checkpoints and cal/screen probabilities saved. Per-label AP, F1 and score contributions are in `per_label_diagnostics.json`; full training histories and initializer hashes are in `results.json`. Source/config hashes unchanged.
