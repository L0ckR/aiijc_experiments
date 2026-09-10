# Feasibility: fold-isolated stack-teacher distillation into one model

**Scope.** Read-only inventory on 2026-09-10. No model, calibration, inference, or score was run for this note. The proposed output is one 11-output student model; Stack7 is used only while training it and is not an inference blend.

## Finding

No completed joint-11 soft-target KD, self-distillation, or teacher-logit experiment was found in the bounded repository inventory. The closest completed work is not KD:

| Prior work | What it actually used | Why it does not answer this question |
|---|---|---|
| [`20260907_nested_quality_hardcases_r01`](../../../siglip/reports/20260907_nested_quality_hardcases_r01/experiment.json) and [`build_nested_quality_hardcases.py`](../../../../scripts/build_nested_quality_hardcases.py#L104) | Frozen SigLIP teachers produced **quality-only hard-case weights** for non-outer rows. | It did not train on probability targets. The downstream weighted run was a single outer-fold quality emphasis; its score interval crossed zero. |
| [`20260907_nested_hardcase_finetune_fold1_r01/results.json`](../../../siglip/reports/20260907_nested_hardcase_finetune_fold1_r01/results.json) | BCE student with those weights. | Its `weighted` cross-calibrated score delta was +0.038332 with bootstrap interval [-0.152222, +0.238595], so it is neither a soft-target test nor evidence to promote weighting. |
| Paired SigLIP quality-ranking studies | Pair/ranking supervision over quality examples. | This is neither multi-label probability distillation nor a joint-11 student. |

The search covered source and experiment cards for `distill`, `teacher`, `soft target`, `KL`, `KD`, and `self-distill`, plus historical hard-case and MixUp records. It found no completed direct match.

## Available teacher material

The completed nested seven-source run has enough frozen material to form train-only teacher targets for a *new* outer-fold student:

| Item | Exact source | What it contains |
|---|---|---|
| Split plan | [`splits.json`](../../../ensembles/reports/20260908_nested_seven_producers_r02/splits.json) | 8,964 IDs; for each outer, disjoint `dev_ids`, `cal_ids`, `held_ids`; three inner fit/validation partitions of dev. |
| Base OOF tensor | [`evaluation/predictions.npz`](../../../ensembles/reports/20260908_nested_seven_producers_r02/evaluation/predictions.npz), keys `o{0,1,2}_dev_inner_oof` | Respectively 3,976, 4,025, and 3,974 rows × 11 targets × 7 sources. Each row is a base-source inner-validation prediction. |
| Frozen meta states | `/mnt/c/Users/doly2/ai_challenge_artifacts/nested_seven_producers_r02/models/meta/outer{0,1,2}_stack7.joblib` | Eleven same-label logistic regressions; stored `fit_ids` equal the matching outer dev split and stored cal/held IDs for provenance. |
| Construction code | [`evaluate_nested_seven_stack_r02.py`](../../../../scripts/evaluate_nested_seven_stack_r02.py#L100-L144) | Builds inner OOF from base predictions, fits Stack7 meta only on outer-dev labels, then predicts cal/held. |
| Contract | [`nested_seven_contract.py`](../../../../src/nested_seven_contract.py#L35-L78) | Rejects overlap and requires every inner validation set to cover dev exactly once. |

The saved meta state is **not** a cross-fitted meta teacher for its own dev rows: it was fitted on all outer-dev labels and can then be applied to the dev inner-OOF tensor. That is conventional in-sample teacher training data, but it should be recorded as such. It is not evidence that individual teacher targets are independent of their row's hard label.

The producer construction nevertheless keeps every outer held label outside the teacher fit: for outer 0/1/2, Stack7 meta `fit_ids` have 3,976/4,025/3,974 IDs, while cal has 1,985/1,974/1,994 and held has 3,003/2,965/2,996 IDs. The base dev jobs also use only the outer dev IDs for fitting. The final evaluation `.npz` itself includes labels and held arrays, so a new KD runner must **not** use that aggregate file as a convenient training input.

## Safe candidate protocol

This is feasible only as a new, fully recorded outer-fold experiment. It should use the already fixed `dino_current` single-model recipe from [`gpu_recipes.json`](../../../ensembles/reports/20260908_nested_seven_producers_r02/gpu_recipes.json): frozen DINO-B six-view cache, fit-only cleaned geometry, 40-epoch head warm-up and fixed 3-epoch partial-ViT horizon. That is the established outer-compatible joint-11 single-model source. Recent screen-only heads are not a defensible "strongest" baseline for this protocol because their 1,553/500/1,021 split and repeated development use differ from the outer folds.

For each outer fold, use two fixed student seeds (42 and 43) and train two otherwise identical students:

1. **Hard-label control:** the declared `dino_current` BCE recipe on outer dev only.
2. **KD treatment:** the same model, initialization, order, optimizer horizon, geometry fitting, and hard-label BCE, plus a fixed binary distillation term against Stack7 probabilities on the same dev IDs. A conservative preregistered choice could be `lambda=0.25`, `temperature=1`; it must not be tuned after any cal or held result. The teacher target is `meta_predict(outer_stack7, outer_dev_inner_oof, width=7)` reconstructed from frozen base OOF files and the matching frozen joblib state.

This means 3 outer folds × 2 seeds × 2 arms = **12 student fits**. A two-fit, one-outer probe can check runtime only; it cannot provide the pooled outer-held comparison requested for a single-model decision.

Required ordering and gates:

- Reconstruct each teacher target from individual inner prediction files plus the matching joblib state. Verify ID order, source order, probabilities, plan checksums, meta `fit_ids`, and that `fit_ids == outer.dev_ids` before the first student fit.
- Student loss reads only outer-dev labels and its dev teacher tensor. It must never read outer cal/held labels, final stack binaries, final stack thresholds, or final stack held probabilities.
- Freeze all per-arm raw student predictions for that outer's cal+held IDs and exact reload replays before reading cal targets. Fit independent student calibration on outer cal only; freeze thresholds/binaries before reading held labels.
- At terminal audit, assert that all teacher fit IDs, source inner fit IDs, student fit IDs, and all geometry/scaler fit IDs are subsets of outer dev; assert that the student has no teacher loss on cal/held IDs.

The use of teacher models trained on the student's **dev** labels is allowed only as train-time distillation. It does not turn Stack7 into the student output and does not expose outer-held labels. If a stricter per-row cross-fitted *meta* teacher is required, the saved artifacts are insufficient: it would require a new nested meta construction that excludes each target row's label from its meta fit (and likely additional inner source fits). Do not label the simpler protocol “cross-fitted KD.”

## Decision

**Feasible and apparently untried, with a material caveat.** The existing artifacts support an outer-held-safe, train-only Stack7-teacher KD test. They do not support claiming cross-fitted teacher targets for dev rows, and the historical quality-weighting result does not justify a predicted gain. The appropriate comparison is the 12-fit fixed hard-label-vs-KD outer protocol above, reported as reused-development validation and a single-model result only.
