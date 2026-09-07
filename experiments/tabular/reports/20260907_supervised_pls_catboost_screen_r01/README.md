# Supervised PLS before CatBoost

Metric-weighted train-only PLS11 was compared with equal-width PCA11 on the same joint frozen SigLIP SO400M and DINOv2-L descriptors plus the same selected geometry. Reducers and CatBoost fit only 1,553 train rows, quality consistency and thresholds fit 500 calibration rows, and the reported score uses 1,021 separate screen rows.

PCA11 scored **12.928243** (`quality_f1=0.651685`, weighted defect F1 `0.641139`). PLS11 scored **12.737743** (`quality_f1=0.621410`, weighted defect F1 `0.652364`), delta **-0.190501**. PLS improved the defect half but lost more on the metric-dominant quality half. Decision: reject this PLS recipe.

This is reused development-screen evidence, not independent OOF or leaderboard evidence. Primary measurements are in `results.json`; exact configuration and command are retained alongside this file.
