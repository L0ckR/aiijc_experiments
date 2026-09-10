# Duration r02: independent priority review

2026-09-10. Read-only review before the two fixed six-epoch results exist. Decision: **proceed with precisely the two declared last4 fits, with no automatic epoch extension or full refit.** This is a defensible bounded comparison, not an evidence-backed expectation of a large jump toward 19/20. The r01 runtime failure supplies no score evidence against the training hypothesis.

## Strongest objection

The prior larger-regime gains are being used to motivate more optimization, but they changed train rows **1553→5461**, updates **585→2049**, and train-fitted preprocessing together. Same-held last4 gains `+0.441373/+0.679411` are real; they cannot tell us whether another three passes over the same5461 objects help. See `experiments/dino/reports/20260910_dino_dense_depth_large_r01/data_scaling_analysis/REPORT.md:27` and `:35`.

There is no demonstrated optimization bottleneck. Actual last4 epoch training losses are `0.11918→0.06569→0.02418` and `0.11089→0.06339→0.02495` (`train.log:62/84/106` and `:236/258/280` in that report). These low final losses are not proof of overfitting, but declining training loss alone does not establish held-score underfitting. Six epochs also stretch the cosine schedule and retain larger learning rates for longer: this is **duration plus schedule**, not a pure test of data shortage or update count. The current13.27/13.37 endpoints remain far from19; extrapolating their historical gains would be unjustified.

The cost is bounded but meaningful: old last4 fits took449.29/485.45 seconds, implying about31 minutes of training for both six-epoch fits before inference and auditing. That is acceptable for one comparison; it does not justify a sequence of8/12/24-epoch rescue runs.

## Why this still outranks the nearest completed alternatives

| Measured alternative | Existing evidence | Priority implication |
|---|---|---|
| Deeper DINO on5461 | all12−last4 full11 `+0.235162/−0.083802`; both intervals include0 (`20260910_dino_dense_depth_large_r01/REPORT.md:5`) | No reason to expand depth and duration simultaneously. |
| Exact-profile SupCon | frozen5890 full11 `+0.092006/−0.006033`; defect points `+0.021191/+0.027451`, both defect intervals include0 (`20260910_profile_supcon_frozen5890_r01/REPORT.md`) | Preserve weak positive defect evidence; no stronger case for expensive scaling. |
| Native PointNeXt fusion | screen local−zero `+0.548708/+0.304886`, frozen5890 `−0.050610/−0.264758` (`20260910_pointnext_frozen_extended5890_r01/adversarial_review/POSTFIT_REVIEW.md`) | Keep the genuine screen signal, but its fixed recipe failed transfer; beating mean is insufficient. |

No measured alternative in this bounded inventory has a stronger demonstrated case for displacing the already fixed two duration fits. This is a relative allocation decision, not an assertion that the new recipe is likely to win.

## One cheaper fallback with a useful missing control

If duration fails, the most useful inexpensive diagnostic is a **fixed evaluation of the two existing5461 saved warm heads** against the same-seed three-epoch endpoints, using the saved frozen DINO cache/scaler and the same cal500/held3003 protocol, with all raw outputs frozen before calibration and all recipes fixed before held scoring. No new model training is needed. The large run's `results.json` contains four depth4/depth12 records, but no matched warm-head held endpoint; the warm checkpoints already exist and are pinned by the duration protocol.

That contrast would distinguish whether the present backbone adaptation contributes anything beyond the larger-data frozen head, which would guide whether more fine-tuning deserves resources. It does **not** establish that warm is better, and comparing unrelated historical small-screen warm scores would not substitute for this control. This is a fallback recommendation, not a request to delay r02 or a newly launched experiment.

## Stopping and interpretation rules

- Complete the predeclared seeds42/43, sixth-epoch endpoints only; compare all11 outputs against their same-seed three-epoch controls. A non-positive full-score delta in either seed stops further duration escalation of this recipe. Keep any observed defect-only or per-label positives in the report without replacing the primary endpoint with them.
- Small positive results in both seeds with intervals spanning0 remain exploratory evidence. They do not warrant automatic full8964 refit, another epoch search, a production replacement or an LB claim. If both improve convincingly, make a separate promotion decision using complete quality/defect contributions and uncertainty; do not select the favorable seed.
- The same original fold0/cal500 have substantial development history, and the two seeds share objects. Conditional object-bootstrap intervals do not account for recipe selection, training variability or the accumulated experiment search. Saving raw predictions before reading held labels prevents current fitting leakage but cannot erase historical selection bias.
- The revised first-update guard changes only four scalar norm comparisons to fixed `rtol=1e-5, atol=1e-6`, motivated by the completed train-only diagnostic. Sampled parameter identity/update and the remaining exact checks stay intact; actual/reference/differences are saved before assertion. That guard is an engineering compatibility check, not evidence of an identical optimization trajectory. It supplies no new metric result and must not be widened automatically after another failure.

No source/config edits, training, held-label calculations or user approval request were performed for this review.
