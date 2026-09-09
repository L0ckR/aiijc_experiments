# Independent audit

**PASS.** The candidate and both saved controls use exact manifest IDs and canonical labels. The intervention replaces 127 full-triangle measurements while preserving 357 local columns, three legacy indicators, and 321 other assembled inputs; the shared raw-v2-derived model mask has 766 columns.

Both candidate v2 recipes, binary matrices, competition scores, every per-label F1/raw AP, and reconciled quality AP replay exactly. Both candidate CBM and preprocessing hashes match and contain 300 trees. The four saved raw-v2/canonical-v2 controls replay with zero raw error and exact binaries/scores.

| seed | comparison | score delta | quality points | defect points | raw quality AP delta | reconciled AP delta | conditional 95% CI |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | full minus raw-v2 | -0.528697 | -0.462312 | -0.066385 | -0.003492 | -0.003492 | [-0.916999, -0.141907] |
| 42 | full minus canonical-v2 | -0.042938 | -0.094791 | +0.051853 | -0.006875 | -0.009342 | [-0.441731, +0.338773] |
| 43 | full minus raw-v2 | -0.023085 | -0.046567 | +0.023482 | -0.002927 | -0.018429 | [-0.638103, +0.575802] |
| 43 | full minus canonical-v2 | +0.151911 | +0.086616 | +0.065295 | +0.000549 | -0.012586 | [-0.436198, +0.761772] |

Full-face measurements do not provide stable improvement: they lose to raw-v2 in both seeds, while the comparison with canonical-v2 changes sign and both intervals include zero. Raw quality AP is also below raw-v2 in both seeds. This reused screen does not support promotion; the bootstrap conditions on fixed fitted models and calibration recipes.
