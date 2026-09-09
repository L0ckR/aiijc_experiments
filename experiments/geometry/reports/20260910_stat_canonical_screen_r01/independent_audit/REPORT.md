# Independent audit

**PASS.** The saved 3,074 IDs follow the exact 1,553 train / 500 calibration / 1,021 screen manifest partition, the partitions are disjoint, and both saved label matrices match canonical `train.csv`. The comparison replaces exactly 487 mesh-stat columns, holds 321 other input columns fixed, and uses the same 766-column train-derived mask in both arms.

All four v2 calibration recipes and binary matrices replay exactly. Competition score, every per-label F1, raw AP, and reconciled quality AP match the primary results; the largest independent manual-score discrepancy is floating roundoff of `1.78e-15`. All model and preprocessing hashes match, and each model contains 300 trees.

| seed | raw-v2 | canonical-v2 | total delta | quality points | defect points | conditional paired 95% CI |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 12.403206 | 11.917447 | -0.485760 | -0.367521 | -0.118238 | [-0.959944, -0.035572] |
| 43 | 12.078475 | 11.903479 | -0.174996 | -0.133183 | -0.041813 | [-0.565108, 0.191139] |

Canonical ordering is a real, label-blind and permutation-invariant input intervention established by the upstream resource gates. Its supervised score is lower in both seeds here, so this branch should not be promoted. The intervals condition on the four fitted models and calibration recipes and the screen is reused development data. These results do not establish why ordering changes performance.
