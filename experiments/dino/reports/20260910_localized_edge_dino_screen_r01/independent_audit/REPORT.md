# Independent localized-edge audit

All four saved-array metrics, calibration recipes, IDs, raw/reconciled quality AP values, and checkpoint hashes replay exactly. The runner reports exact checkpoint-forward replay on calibration plus screen; this audit did not reload the heads.

The overlay changes score by **+0.031421** for seed 42 (conditional bootstrap95% `[-0.232696, 0.291157]`) and **-0.057262** for seed 43 (`[-0.445398, 0.331706]`). Quality F1 rises slightly in both seeds, but reconciled quality AP changes by -0.004961/-0.009365. Predeclared defect changes are inconsistent: lowpoly is slightly negative both; noisy +0.00941/-0.01200; open -0.02335/-0.12388.

This reused screen does not support promotion or a production/LB claim. The bootstrap conditions on the fitted heads and fixed calibration and excludes training-seed uncertainty.
