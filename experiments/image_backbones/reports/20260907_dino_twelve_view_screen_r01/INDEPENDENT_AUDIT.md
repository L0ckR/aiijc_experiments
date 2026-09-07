# Independent post-run audit

**PASS.** All four saved arms replay exactly from `predictions.npz`: competition score, quality F1, support-weighted defect F1, eleven per-label F1 values and eleven AP values. The canonical 1,521 calibration+screen IDs and labels are aligned; the evaluated screen has 1,021 rows. All pinned input hashes and the executed runner hash remain unchanged. The six-view and twelve-view arms consume prefixes of the same `[3074,12,2048]` frozen cache; no historical six-view PNG/cache enters this comparison.

| Seed | Six score | Twelve score | 12−6 | Conditional paired bootstrap 95% CI | Quality AP Δ |
|---:|---:|---:|---:|---:|---:|
| 42 | 13.057797 | 12.721112 | -0.336685 | [-0.918801, 0.239275] | +0.001701 |
| 43 | 13.104904 | 13.285665 | +0.180761 | [-0.214291, 0.526916] | -0.014579 |

The direction reverses across seeds and both intervals cross zero. This fixed matched screen provides no stable evidence that the six added diagonal views improve the head. The 12-view treatment also changes 546/500 binary cells for seeds 42/43, so the result is not a small local correction. Screen1021 is reused development data, and calibration-selected epochs differ for seed 43 (six epoch 6, twelve epoch 8); the result is screening evidence rather than independent validation.
