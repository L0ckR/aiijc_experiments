# Equal-budget BCE versus metric loss: no demonstrated difference

Both individual models completed three training epochs with the same fold-1 source head, architecture, resolution, optimizer schedule, batch/accumulation, trainable blocks and augmentation settings. Configuration equality was checked after normalizing omitted defaults; only loss and output path differ. Each model uses its best validation-selected checkpoint after that full budget.

| Model | Selected epoch | Same-row tuned score | Within-fold cross-calibrated score |
|---|---:|---:|---:|
| Metric BCE | 1 of 3 | 14.536752 | 14.232869 |
| Standard BCE | 2 of 3 | 14.412202 | 14.221909 |

BCE minus metric cross-calibrated delta is **−0.010960**, paired 95% bootstrap interval **[−0.214542, +0.196711]**. BCE gains 0.004348 quality F1 but loses 0.005444 weighted defect F1. This does not establish a useful loss advantage in either direction and does not support an approach toward score 19 by changing this loss alone.

The immutable BCE snapshot was published only after history contained epochs 1, 2 and 3, its CSV reproduced the best completed history score, source files remained unchanged through the audit, and the immutable metric snapshot checksum was verified. Snapshot files are read-only. No weights were copied or live training outputs modified. The compared CSVs contain the same original validation IDs and are evaluated with the existing shared within-fold calibration splits and 200 paired bootstrap resamples, without blending models. Checkpoint and feature selection used validation labels, so this is reused development validation, not pristine holdout evidence.

Artifacts: `reports/single19_bce_fold1_final/{snapshot,comparison,history,config}.json` and `oof_image_fold_1.csv`. Helper: `scripts/single19_bce_fold1_final_audit.py`; the existing metric audit helper was not edited.
