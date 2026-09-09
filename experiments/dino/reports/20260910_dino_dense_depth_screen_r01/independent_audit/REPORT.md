# Independent completion audit

**PASS.** All four saved 1,521-row artifacts have exact calibration+screen IDs and canonical labels. CPU recomputation reproduces every block-v2 recipe, binary prediction, competition score, per-label F1, raw AP, and reconciled AP. The maximum metric discrepancy is `1.11e-16`.

Each arm records 585 successful updates and zero skips. The expected 4 or 12 trainable blocks all have finite positive first-update gradient norms, and the sampled parameter in the earliest trainable block changed finitely and nonzero. Warm-head SHA is identical between depths within each seed. All checkpoint hashes and depth/seed/epoch/training-row metadata match, and checkpoint preprocessing equals the saved report preprocessing.

The GPU producer reloaded each saved trainable state over pinned external weights and reproduced all raw probabilities exactly (`max_abs=0`) and calibrated binaries exactly. This CPU audit verifies that saved evidence and artifact hashes; it does not rerun DINO inference.

| seed | depth4 score | depth12 score | depth12−depth4 | quality points | defect points | conditional paired 95% CI |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 13.004630 | 12.900769 | -0.103861 | -0.262549 | +0.158689 | [-0.578632, +0.330956] |
| 43 | 12.961685 | 12.766534 | -0.195151 | -0.336571 | +0.141420 | [-0.730062, +0.294081] |

Raw quality AP changes are `-0.003051` for seed42 and `+0.014619` for seed43; reconciled quality AP changes are `-0.011247` and `+0.022146`. Dense depth12 loses total score in both seeds because its consistent defect gain is smaller than its quality loss. Both intervals include zero. This reused development screen does not support promotion.
