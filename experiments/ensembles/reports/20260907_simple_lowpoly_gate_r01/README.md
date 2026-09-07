# Simple/lowpoly baseline-versus-stat gate r01

**INVALID protocol; do not use the scores below.** The group calibration objective weighted labels with full-fold supports, which read held labels. It also constructed the baseline-decision gate feature with fit-only thresholds on calibration but with the current cal-fitted threshold on held, creating a calibration/deployment feature mismatch. The fitted gate models remain reusable because their labels were internally cross-fitted inside `fit`; corrected calibration and prediction are recorded in separate `20260907_simple_lowpoly_gate_r02` without refitting.

This bounded CPU experiment changes only `OUTPUT:lowpoly` and `OUTPUT:simple`. For each saved outer partition and seeds 42/43, gate labels were constructed only inside `fit`: baseline/stat decisions were internally three-fold cross-fitted, and on their disagreements the target is one exactly when stat is correct. Logistic and depth-2 CatBoost gates fit only those disagreement rows. A single group threshold, including an explicit `1.01` zero-change option, was selected on calibration for both labels together. Held predictions start from the exact saved current baseline. Quality and the other eight defect labels are byte-identical.

| Method | Seed | Baseline | Candidate | Δscore | Changed cells | Paired 95% CI |
|---|---:|---:|---:|---:|---:|---|
| Logistic gate | 42 | 13.901973 | 13.898780 | −0.003193 | 2 | [−0.008691, 0.000000] |
| Logistic gate | 43 | 14.397465 | 14.385007 | −0.012459 | 29 | [−0.029320, 0.001079] |
| CatBoost gate | 42 | 13.901973 | 13.898650 | −0.003322 | 6 | [−0.012024, 0.003774] |
| CatBoost gate | 43 | 14.397465 | 14.389034 | −0.008431 | 44 | [−0.030655, 0.011607] |

No pooled result is positive. Logistic calibration selected zero-change in three of six outer/seed blocks; CatBoost selected it once. Only one of the twelve nontrivial method/outer/seed comparisons was positive on held (`+0.008740`, CatBoost seed43 outer2).

The failure is consistent with the fit-only disagreement labels. Across blocks, stat is correct on 29–53 of 100–138 lowpoly disagreements while baseline is correct on 62–86; for simple, stat is correct on 27–55 of 99–140 disagreements while baseline is correct on 72–99. The gate therefore tries to recover a minority of useful switches from a strongly adverse action prior. Available source-logit/disagreement features did not identify those switches reliably.

The numerical table is retained only as invalidated provenance. No decision may be based on it; use corrected `r02`.
