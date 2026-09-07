# Independent post-run audit

**PASS.** All six candidate matrices replay exactly from the saved predictions. Quality and every nonselected defect are bitwise identical to the selected SigLIP baseline. Per-label score contributions sum to each full competition score, all pinned hashes are unchanged, and all 1,000-draw paired intervals replay exactly.

| Seed | Fixed posthoc arm | Score delta | Conditional 95% CI |
|---:|---|---:|---:|
| 42 | abstract only | -0.005419 | [-0.031900, 0.015780] |
| 42 | noisy only | -0.006515 | [-0.028240, 0.016958] |
| 42 | abstract + noisy | -0.011933 | [-0.048009, 0.019148] |
| 43 | abstract only | +0.010781 | [-0.016397, 0.036731] |
| 43 | noisy only | -0.014807 | [-0.031892, -0.003509] |
| 43 | abstract + noisy | -0.004026 | [-0.036063, 0.027475] |

The fixed 10% splices do not preserve a stable gain. Five of six deltas are negative; the sole positive abstract seed43 result has an interval crossing zero. The apparent direct DINO12 per-label improvements therefore do not transfer reliably into this frozen SigLIP blend. Label selection and evaluation used the same reused screen, so these results are posthoc development evidence only.
