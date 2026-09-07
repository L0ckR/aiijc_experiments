# Large-gain strategy audit

This is a completed analytical audit, not a new trained candidate. The reference is SigLIP metric fold0 OOF with three-way cross-calibration: score14.288070, qualityF1 .725159, support-weighted defectF1 .703648, 3003 rows. The fold has already informed development decisions, so it is not a pristine holdout.

## What would materially move the score?

Quality confusion: TP343, FP146, FN114, TN2400. Keeping all other predictions fixed, recovering40 missed good objects would add .517177 score; rejecting40 false good objects would add .320158. Recovering80 missed good objects would add .994028. These are oracle scenarios with no new mistakes, not forecasts or validated gains.

116 of146 false-good objects have at least one of simple/lowpoly/noisy. Perfectly rejecting those116 would add1.013475 through quality alone. In contrast, the intersection/scale group covers12 false-good objects and has .093168 quality-only oracle budget. These overlapping defect groups must not be added together; direct defect-F1 gains are excluded from these budgets.

The near-good fine-tune selected5146/5968 train objects (86.23%). After normalization its nominal factor2 became1.073961 on this broad group and .536980 elsewhere. It was not targeted OOF hard-case mining. A failed run with these weights does not test an actual hard-case specialist.

## Audit of already-tried directions

- `reports/detail_crop_audit.md` and `scripts/extract_siglip_detail_tiles.py`: four75% crops per view with maximum descriptor pooling have already been implemented. Repeating generic global+crop extraction is not a new proposal.
- `reports/single19_resolution512_fold1_independent/review.json`: 512px versus the matched384px pool+last4 control gave only+.009062; the larger+.153849 comparison changes another part of the recipe. Both intervals include zero.
- `reports/single19_quality_curriculum/decision.json`: prior training-prediction-based curriculum gave mean−.150296; `reports/single19_quality_strata_gate/paired_audit.json` gave mean−.178898. These frozen-feature experiments do not establish benefits from harder loss weighting.
- Dense patch-to-reference matching was not found in the searched project scripts or indexed results. Existing detail extraction pools each crop and then takes a maximum, which cannot reproduce spatial maps of patch-normality distances.

## First new hypothesis: semantic-conditioned patch normality

Use DINO patch tokens before image-level pooling. Preserve view and spatial positions; exclude background. Select reference objects by whole-object semantic similarity, then compare foreground patches against normal patches from training good objects. Distances, coverage and cross-view agreement become evidence for a quality residual. This can potentially reject defective objects and recover normal detailed objects; either improvement must be measured alongside newly introduced errors.

Primary method references: [AnomalyDINO paper](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf), [official implementation](https://github.com/dammsi/AnomalyDINO), and [UniVAD component matching](https://github.com/FantasticGNU/UniVAD). Their industrial/other-dataset findings do not establish performance on our semantically heterogeneous normal-map renders. Semantic conditioning here is our proposed adaptation.

Protocol proposed at the time of this audit; subsequently tested in [DINO patch normality](../../../dino/reports/20260907_dino_patch_normality_screen_r01/README.md), with a separate disjoint bank replacing cross-fit banks:

1. Cache dense foreground DINO tokens with coordinates and source item IDs; preserve the global branch. No repeated full-backbone fine-tuning at this stage.
2. Build references from training objects only. Compute meta-training features with cross-fit reference banks and exclude every view of the query object; calibration and screen labels never enter the bank. Match the effective reference count across stages.
3. Compare a matched control using the current visual quality evidence with the same model plus patch-normality evidence. Keep ten defect outputs frozen for the first measurement. Do not label every patch of a defective object as defective.
4. Report score, quality FP/FN transitions, bootstrap uncertainty, class-wise side effects and coverage of semantic references. Insufficient semantic reference coverage is a failure condition to diagnose, not evidence that a rare object is defective.
5. Replicate a promising fixed recipe on another original fold before full-data refit and submission. +.5 is a research target for substantial improvement, not a prediction and not an automatic rejection threshold for smaller reliable gains.

## Second hypothesis if patch normality lacks coverage

Learn spatial surface-change evidence from original geometry versus controlled smoothing/subdivision, conditioned on the global object's semantics. Evaluate local fields and correspondence rather than15 pooled scalar statistics. Synthetic changes can support auxiliary learning but must not receive automatic competition defect/quality labels. Validate on original real held meshes. This is a separate, more expensive experiment.

The earlier small descriptive probes do not prove an entire method family useless: a lower AUC on a nested larger sample or overlapping CGAL pair counts alone cannot establish zero incremental value. OCR's positive two-seed+.049406 likewise remains development evidence worth preserving; it is insufficient evidence for a large leap.

Exact inputs, source hashes, scalar results and executable command are saved beside this file. No new training or submission was performed by this audit.

Follow-up: the patch screen measured only+.019962 versus zero auxiliary features, with an interval including zero. A second approach now uses [strict inner-OOF hardcase mining](../../../siglip/reports/20260907_nested_quality_hardcases_r01/experiment.json) and a [matched visual fine-tune pair](../../../siglip/reports/20260907_nested_hardcase_finetune_fold1_r01/experiment.json). These are separate experiments, not results of the analytical oracle audit.
