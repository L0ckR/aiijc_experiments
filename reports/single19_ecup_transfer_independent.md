# Independent transfer audit: E-CUP task 3

Reviewed local checkout `/tmp/ecup-task-3-review.zo3L0P`, exact commit
`abfd9c05490e41b5693991acae5373b92e893d71`, on 2026-09-06.
Read `docs/solution.md`, `docs/experiments.md`, `src/train_seq.py`,
`src/train_two_stage.py`, `src/blend.py`, `src/calibrate.py`, and
`pipeline/jobs.json`. No external code executed, no network/GPU/producer actions.

## What the source actually establishes

The task is 30-day user GMV regression. Its main sequence network combines
52 weekly tokens and a 14-day tail, a zero-inflated lognormal head, shorter-horizon
and order-count auxiliary losses. It trains on weekly historical anchors.
Reported final gains are largely contributions to an ensemble, including
20-seed bags and 33 correction forms inferred from 41 leaderboard submissions.
They are not controlled improvements of a single model on multilabel F1.
The job registry contains 397 train entries, 179 predict entries and five GBM
entries; 144 train entries have `for_final=true`. These are workflow counts,
not 144 independently validated model-level improvements.

| Method | Transfer decision |
|---|---|
| Leaderboard quadratic probes and residual blends | Reject for this goal. RMSLE is squared error in log space, allowing quadratic correction equations. Thresholded F1 has no corresponding law. Prediction blends also violate the requested individual-model focus. |
| Two-stage purchase probability × positive conditional log amount | Do not copy. This expresses the conditional mean for a continuous zero-inflated target and uses two estimators. Our outputs are eleven binary labels. The related joint quality/defect state construction was already screened in `single19_head_joint_audit.md`. |
| Monotone log-prediction calibration | No new representation. Strictly increasing transformations preserve ranking/AP and attainable threshold partitions. Existing calibration-only threshold selection already addresses this component. The source's self-calibrated evaluation is explicitly an upper bound, not transferable validation evidence. |
| Best epoch by `rank_ep` | Do not copy onto our screen. `train_seq.py:953` minimizes RMSLE over 51 additive log shifts on the same validation labels; despite its name this is not AP/rank accuracy. Keep fixed final epochs and separate calibration. |
| Random history truncation | Time recency has no natural equivalent among six spatial views. Closest previous random 4/6-view training lost both SigLIP seeds (`fast_idea_validation.md:867`). Do not repeat it under a new name. |
| Short-window branch and platform context | Recent/past semantics and time-varying population context are absent. Dense/local/view-transformer counterparts have already been screened. Test-time label/cohort aggregates would not be a legitimate new input. |
| Auxiliary prediction targets | Transfer the principle, not the source's count formula. Our defect-count auxiliary was already tested: expanded deltas +.360595/-.034229, mixed (`fast_idea_validation.md:1182`). Two distinct remaining hypotheses are below. |
| Independent temporal panels and shrinkage | Retain the validation lesson: prevent overlapping targets from fabricating gains. For us, preserve fixed IDs/folds and independent replication. The reused compact screen is development evidence, not an unbiased final estimate. |

## Fixed hypothesis 1: per-view defect MIL auxiliary (authorized CPU screen)

Novelty search across `src`, `scripts`, and reports found no previous separately
supervised per-view MIL auxiliary. The existing primary class-specific attention
in `src/frozen_view_head.py` is not this loss. Count supervision and view dropping
are also distinct.

Use the existing frozen SigLIP six-view descriptors and geometry. From the shared
256-dimensional projected view tokens, a separate linear head emits ten defect
logits per view. Bag logits are `logsumexp(logits, views) - log(6)` with fixed
temperature 1. Train `main_metric_BCE + .1 * auxiliary_defect_BCE`, using the same
train-fitted positive weights; auxiliary label weights are normalized defect
supports. Apply object labels to the aggregated bag only. In particular, do not
broadcast a bad object's quality label onto every view: a defect may be hidden.
The main eleven-logit inference path is unchanged, and the auxiliary head is
unused at inference. This is one learned classifier, not a prediction ensemble.

Exact matched control allocates and executes the same auxiliary head with zero
loss coefficient. Initialize it under `fork_rng`, retaining original main-head
parameters and RNG. Existing tests prove zero-control logits, one AdamW update
and RNG match the original head, plus permutation invariance, geometry exclusion
and auxiliary gradients reaching the shared projection.

Protocol: immutable `reports/single19_metric_rank_control/manifest.json`,
1553 fold2 train / 500 fold1 calibration / 1021 fold1 screen. Reuse hash-verified
`single19_sam_package/data.npz` and its pinned descriptor cache; no split or
feature selection changes. Seeds 42/43, each zero vs auxiliary, eight epochs,
batch64, AdamW lr5e-4, weight decay .01, cosine horizon8, gradient clip5.
Final epoch only. Fit all scalers and positive/label weights on train only;
choose existing thresholds/quality-consistency settings on calibration only.
Report screen score, both F1 components, all-label AP, and paired row-bootstrap
1000 draws (same resampled rows across both seeds, seed20260906), with fixed
calibration predictions. Gate: mean delta >=.15, both seed deltas positive,
quality AP nondecreasing in both. No hyperparameter sweep or GPU promotion on a
single favorable seed. A passing development gate still requires expanded/fold
replication. Hypothesis can fail if bag supervision emphasizes visually easy
local defects while reducing the global quality representation.

Implementation: `src/single19_view_mil_aux.py`,
`scripts/single19_view_mil_aux.py`, `tests/test_single19_view_mil_aux.py`.
Completed results are under `reports/single19_view_mil_aux`: mean delta +.00126918, paired95% CI [-.18009125,+.18385378], mixed seed and QAP directions. Gate false; no expansion or GPU. See `single19_view_mil_aux_status.md`.

## Fixed hypothesis 2: visual-only geometry auxiliary (documented, not launched)

Predict four physical primitive targets from the mean shared projected visual
token using one auxiliary Linear(256,4): `log_faces`,
`adjacent_normal_cos_std`, `boundary_edge_ratio`, `log_components` from the
existing primitive geometry table. This asks the visual projection to preserve
shape complexity and discontinuity information already available to the main
classifier's geometry branch. Do not feed geometry into the auxiliary predictor,
which would create a trivial copy task. This is utilization of existing signal,
not evidence of new information. It differs from count-label auxiliary and the
failed DINO masked-normal reconstruction pretraining.

Same split, inputs, optimizer, epochs, seeds, allocated zero-loss control and
acceptance criterion as hypothesis1; coefficient fixed .1 on mean SmoothL1
(beta1) of four train-standardized targets, training medians for missing values,
training standard deviations floored at1e-6, standardized values clipped to
[-5,5]. Drop the auxiliary branch at inference. No target or coefficient search.
No result is claimed, and it must not run concurrently as a hidden second sweep.

## Verdict

The source suggests auxiliary representation learning, not a credible immediate
route from roughly14 to19. One novel, bounded MIL experiment is now authorized;
the geometry regression alternative remains a written protocol. Closed count,
view-drop, calibration and ensemble branches should not be recycled.
