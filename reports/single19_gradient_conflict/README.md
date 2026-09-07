# Quality–defect gradient conflict: negative audit

**Decision: no PCGrad/quality-only gate.** PCGrad-style updates were not found in the experiment registry, but this diagnostic does not support their causal premise. A disjoint quality/defect branch experiment already exists and lost both seeds; repeating quality-only isolation would duplicate that direction.

Loaded exact saved `models_siglip2_bce_fold1_v1/fold_1.pt` (BCE40epoch head; fold1 excluded from training). Used1,024 deterministically selected original-training rows:536 fold0 and488 fold2,16 batches of64,7–14 quality-positive objects per batch. Frozen SigLIP6×2304 features and the checkpoint's geometry columns/median/mean/std were used unchanged. Positive and metric loss weights were fitted only on all original fold1-training rows. No eval/calibration/test labels entered this audit.

Measured quality versus summed-defect gradients on the actually shared project, geometry and hidden global-head parameters. Class-specific output rows were excluded because they do not share task coordinates. Both tasks use the same forward and dropout mask. No parameter/optimizer update was made; the entire state_dict and checkpoint SHA remained exactly unchanged.

| Objective / mode | Mean cosine | Negative full-shared dot | Joint shared update harms quality | Quality/defect norm median |
|---|---:|---:|---:|---:|
| BCE / eval |+.1914|0/16|0/16|.3224|
| metric BCE / eval |+.2610|0/16|0/16|2.6254|
| BCE / train dropout |+.1602|0/16|0/16|.2807|
| metric BCE / train dropout |+.2224|0/16|0/16|2.2051|

Neither task had a positive loss directional derivative along the negative joint shared gradient. Isolated group conflicts occurred only in1/16 eval geometry batches under BCE and1/16 eval global-head batches under metric BCE. Such sparse sub-group conflicts do not justify replacing globally cooperative shared gradients. A projection rule triggered only by a negative aggregate quality–defect dot product would do nothing on these sampled batches.

Prior evidence from `reports/colab_separate_results.json`: separate branches scored12.80493/13.05753 versus13.78245/13.76051 controls, deltas−.97751/−.70298. That older gate changes capacity and RNG, so it is evidence against repeating the approach, not a perfectly isolated causal experiment. Quality weighting also lost both seeds (13.30364/13.47297); ASL lost both (13.55846/13.71241). Closed ranking/strata trials remain separate negative evidence rather than proof about gradient surgery.

Limits: this is one selected frozen-head checkpoint and finite train batches, not the training trajectory or a fine-tuned encoder-gradient audit. It does not rule out transient interference elsewhere, establish a population-wide absence of conflict, or diagnose all multi-task negative transfer. It does rule out claiming measured support for a new expensive gate from this state. The remaining quality deficit cannot presently be blamed on antagonistic shared gradients.

Audit finished in2.78s CPU with2 threads. Two diagnostic tests passed (sign/first-order directional derivative, zero/cooperative gradients). Full IDs, hashes, per-batch and per-group measurements are in `audit.json`; script `scripts/single19_gradient_conflict.py`. No training gate, GPU or network action was launched.
