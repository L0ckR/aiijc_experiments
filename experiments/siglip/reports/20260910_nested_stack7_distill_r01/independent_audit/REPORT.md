# Independent completion audit

The registered CPU-only verifier completed successfully once in 29.82 seconds (exit 0). All 12 checkpoint replays and all 12 saved calibration binaries matched exactly. All three teacher probability tensors and their temperature-2 targets were independently reconstructed from the pinned inner predictions and saved Stack7 coefficients.

The audit reconstructs all three Stack7 teachers from the 63 pinned inner prediction artifacts and saved outer meta coefficients, checks the temperature-2 targets, replays all 12 frozen students in contiguous batches of 64, independently refits each calibration recipe on its outer calibration partition, and verifies exact raw and binary predictions. It then recomputes per-outer and pooled metrics/AP and 2,000-replicate paired bootstraps stratified by outer fold.

On the canonical pooled 8,964 rows, Stack7 KD minus hard-target training was **+0.648496** for training seed 42 (conditional paired bootstrap mean +0.646060, 95% CI [+0.498774, +0.795922]) and **+0.504307** for training seed 43 (mean +0.504985, 95% CI [+0.357321, +0.655340]). The corresponding quality/weighted-defect F1 changes were +0.040440/+0.024410 and +0.028538/+0.021892.

The teacher meta models are fitted in-sample on each outer development partition. The three outer folds are reused development data. Results therefore measure a controlled nested-development comparison and are not pristine external validation.
