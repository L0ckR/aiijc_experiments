# Direct Qwen features with CPU CatBoost

Completed fixed comparison on1553 train /500 calibration /1021 development-screen objects. The input is either the existing766 geometry features or those same features plus4608 frozen Qwen2-VL values (three1536-dimensional vectors). No PCA was applied.

| Seed | Geometry only | Geometry + Qwen | Δ score | Quality contribution | Defect contribution |
|---|---:|---:|---:|---:|---:|
| 42 | 12.020793 | 12.795797 | +0.775004 | +0.475009 | +0.299996 |
| 43 | 11.700866 | 12.939533 | +1.238667 | +0.877841 | +0.360826 |

Mean paired Δ is **+1.006836**. This measures the addition of frozen Qwen features to this CatBoost geometry control. It is not a gain over the stronger SigLIP/DINO models or best leaderboard ensemble.

Both arms use MultiLogloss,300trees,depth5,learning_rate.05,l2_leaf_reg10,border_count64 and four CPU threads. There is no early stopping, hyperparameter search or screen-based selection. Each arm uses the same calibration-only `optimize_quality_blend` procedure, so the reported difference includes its fitted thresholds and quality rule. Total runtime199.761seconds.

The screen was used in earlier experiments and is not a fresh independent evaluation. Frozen semantic features were extracted without labels, training uses only the1553 designated rows, and sample order plus labels were checked against the manifest and train.csv. Source and prediction SHA256 values are in [results.json](results.json). Saved CBMs remain in the canonical ignored model directory.

The largest descriptive per-defect improvements include abstract/set and rare scale. A large F1 change for a rare label does not have the same score weight as quality or frequent noisy/lowpoly/simple. No submission is justified by this standalone score alone.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [primary predictions](primary_predictions.npz).
