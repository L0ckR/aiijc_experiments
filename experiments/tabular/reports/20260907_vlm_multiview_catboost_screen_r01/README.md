# Six-image Qwen features with fixed CPU CatBoost

This run changes only Qwen2-VL image presentation: six separately framed normal-map views replace the prior 3x2 sheet, while retaining direct 4608-dimensional frozen Qwen features, the same 766 geometry columns, split, CatBoost configuration and calibration-only protocol. The geometry-only controls replayed the old-sheet scores exactly, establishing shared runner and data alignment.

| Seed | Old sheet Qwen + geometry | Six-image Qwen + geometry | Score delta | Quality F1 delta | Defect F1 delta | Quality AP delta |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 12.795797 | 12.436591 | -0.359206 | -0.038677 | +0.002757 | -0.008820 |
| 43 | 12.939533 | 12.653323 | -0.286211 | -0.016177 | -0.012445 | -0.011250 |

The per-label F1 and AP differences are reproduced from the two primary prediction NPZ files. `scale` worsens in both seeds; `artifacts` F1 rises but does not compensate for lower quality. Both scores and quality AP are lower, so six-image presentation is not promoted.

The completed feature cache contains 3074 finite 3x1536 vectors, exact manifest IDs, and a label-free extraction contract. CatBoost trained only 1553 rows; `optimize_quality_blend` used only calibration500; screen1021 is descriptive evaluation. Runtime was 189.442 CPU seconds with four threads.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json), [matched comparison](matched_old_sheet_comparison.json), [raw predictions](primary_predictions.npz).
