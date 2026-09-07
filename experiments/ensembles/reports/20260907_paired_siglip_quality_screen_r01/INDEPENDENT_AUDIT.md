# Independent audit

PASS for saved-artifact integrity. Final runner SHA is `eed604ab27d709ed8909b6e51c8d452b7559b80dd887af5e09ca8195b982a5f4`; every recorded source hash remains unchanged. IDs exactly match the fixed 500 calibration plus 1,021 screen rows. All six saved scores and quality AP values replay exactly. Every candidate and `warm_direct` preserves all ten warm defect decisions bit-for-bit; score deltas equal `10 × Δquality F1` within `3.11e-15`.

The matched causal comparisons are positive in thresholded quality score but negative in ranking AP:

| Comparison | seed 42 Δscore / ΔAP | seed 43 Δscore / ΔAP |
|---|---:|---:|
| semantic − BCE | +.046594 / −.000665 | +.040891 / −.003125 |
| semantic − random pairs | +.023377 / −.005163 | +.061750 / −.003884 |

Against the comparable direct-quality warm calibration, semantic pairing is +.071906 for seed42 and −.043057 for seed43. It changes 13 and 25 quality decisions respectively. Thus the preregistered gate fails: the effect is below +.15, does not beat direct warm for both seeds, and AP is worse than both paired controls for both seeds. The small consistent semantic-versus-control F1 effect is evidence about matching under this frozen-head assay, not evidence for GPU scale-up and not a disproof of visual representation training.

Historical `warm` uses the original quality reconciliation, while `warm_direct` and all adapted arms use direct quality thresholding on the same calibration500. Adapted-versus-historical-warm remains a calibration-confounded contextual number. The primary causal comparisons are semantic versus BCE/random, with `warm_direct` as the matched no-adaptation reference.
