# Frozen Qwen–CatBoost as a defect expert

Fixed blend:90% saved frozen-SigLIP probabilities and10% Qwen4608+geometry CatBoost. Two predefined variants modify only abstract/partial/set/simple or all ten defects. The saved baseline quality decision remains exact; only thresholds for the changed labels are fit on500 calibration objects. Evaluation uses the existing1021-object development screen.

| Seed | Arm | Baseline | Candidate | Δ | Conditional95% CI |
|---|---|---:|---:|---:|---|
| 42 | semantic_four | 13.625639 | 13.641985 | +0.016346 | [-0.027107, +0.059581] |
| 42 | all_defects | 13.625639 | 13.643876 | +0.018237 | [-0.039896, +0.076707] |
| 43 | semantic_four | 13.546130 | 13.603525 | +0.057396 | [-0.034189, +0.136532] |
| 43 | all_defects | 13.546130 | 13.632607 | +0.086477 | [-0.011030, +0.199416] |

All point estimates are positive, but all conditional500-draw bootstrap intervals contain zero. This preserves a small complementarity hypothesis; it does not establish a reliable gain or justify replacing the submitted model. There was no search over weights or label groups. The interval is conditional on the trained models and does not account for reuse of the development split.

Source hashes, IDs/labels checks, exact quality invariant and per-label official score contributions are recorded in [results.json](results.json). [Card](experiment.json), [config](config.json), [command](command.txt).
