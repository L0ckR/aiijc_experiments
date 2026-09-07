# Simple/lowpoly exact-block gate r02

This is the authoritative corrected run. `r01` is invalid for three reasons: it used full-fold label supports during calibration, used different baseline decision recipes on calibration and held, and constructed gate labels against a 50/50 SigLIP/DINO baseline instead of the exact current `.45 SigLIP + .45 DINO + .10 stat` defect block. A failed no-refit correction exposed the third issue before producing predictions; its provenance is retained in `failed_recalibration_attempt.json`.

`r02` refitted the same prespecified 24 small CPU gates. Gate-label baseline/stat decisions are internally three-fold cross-fitted inside `fit`. Baseline thresholds are fitted on calibration and applied identically to calibration and held; held baseline decisions are asserted equal to the exact saved current baseline. Stat thresholds remain fit-only. A single simple/lowpoly group threshold, including zero-change, uses calibration supports and labels only. Quality and the other eight defect labels are frozen.

| Method | Seed | Baseline | Candidate | Δscore | Changed cells | Paired 95% CI |
|---|---:|---:|---:|---:|---:|---|
| Logistic gate | 42 | 13.901973 | 13.900060 | −0.001913 | 1 | [−0.005906, 0.000000] |
| Logistic gate | 43 | 14.397465 | 14.397465 | 0.000000 | 0 | [0.000000, 0.000000] |
| CatBoost gate | 42 | 13.901973 | 13.909013 | +0.007040 | 20 | [−0.005413, 0.018013] |
| CatBoost gate | 43 | 14.397465 | 14.394144 | −0.003322 | 6 | [−0.012021, 0.004043] |

Calibration selected zero-change in eight of twelve method/outer/seed blocks. Logistic has no positive outer block. CatBoost has one positive block for seed42 (`+0.016827`), one negative for seed43 (`−0.008989`), and all others zero. The only pooled positive result is tiny, seed-specific, and its paired interval crosses zero.

Decision: **NO-GO**. The exact-block gate does not extract stable simple/lowpoly headroom. Do not use `r01` scores, do not select CatBoost seed42, and do not infer a leaderboard gain from this reused fold-0 exploratory result.
