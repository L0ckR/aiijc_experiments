# Independent audit of r03

Status: **PASS**. The saved `predictions.npz`, calibration recipes, metrics, labels, split IDs, model files, and preprocessing files replay exactly.

The executed contract contains four fixed CatBoost `MultiLogloss` fits: two arms by seeds 42/43, 300 trees, depth 6, no early stopping. `FeatureCleaner` and missing-value medians are fitted only on the 1,553 training rows; v2 thresholds and quality reconciliation are fitted only on the 500 calibration rows. The screen contains 1,021 different IDs. The nominal `all_cleaned808` arm has 766 columns after train-only cleaning; the ablation removes 56 named `_skew`/`_kurtosis` columns and retains 710.

| seed | full score | no-tail score | delta | conditional paired 95% CI |
|---:|---:|---:|---:|---:|
| 42 | 12.131011 | 12.115735 | -0.015276 | [-0.473987, 0.447703] |
| 43 | 12.093825 | 11.710781 | -0.383044 | [-0.936407, 0.122378] |

All four recipes and binaries are byte-exact on replay. Competition scores, every per-label F1, every raw AP, and reconciled quality AP agree with `results.json` (maximum observed discrepancy is numerical roundoff of 1.78e-15 in the independent manual score). All model and preprocessing SHA-256 values match, and every model reports 300 trees.

This fixed ablation gives no stable benefit: both point estimates are negative and both conditional intervals include zero. It uses the previously reused development screen and a matched MultiLogloss geometry comparator, so it is not an independent validation result and does not directly measure production stack7.

Source-review limitation: the runner casts labels to `int8` before checking binary values, which would weaken the generic guard for malformed fractional labels. The pinned canonical label file is independently verified against the saved binary labels, so this does not affect r03.
