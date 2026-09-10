# Duration completion r03: implementation review

2026-09-10. Read-only review of the actual runner, its complete diff against executed r02, configuration, experiment card, three test definitions and the imported initialization/loader/inference/precision helpers. No tests, model execution, metrics, process changes or shared-file edits were performed. At this review, `raw_complete.json`, `calibration_complete.json`, `results.json` and `failure.json` were absent. This is an implementation review, not a completed numerical audit.

**Decision: no material implementation defect found. The source implements the newly declared completion experiment; no further source change or interruption is requested.**

Verified actual SHA256:

- `scripts/train_dino_duration_completion_r03.py`: `ed158b2c36becc89200bd65036e6f5c92b54dd51511164bb3051f9a6f2cb1be8`.
- `config.json`: `a449836c9671aaaba87b1bf38f2b5e847ba3d80cdfda3c1e6e9d5d8874b38ecf`.

## Decision-to-code correspondence

1. **Reuse is explicit and precedes scoring.** Runner lines 75–81 validate seed42, depth4, six epochs, exact training IDs/preprocessing, 4098 successful and zero skipped updates, original precision/warm/pretrained/config provenance. Lines 123–141 check its full six-epoch orders, ordered 3503 raw IDs, exact previous replay, trainable parameter coverage and a newly executed full raw replay with error exactly zero. The record retains the original checkpoint and marks `fit_origin='preserved_r02'`; the reused epoch's placeholder loss is explicitly marked as not recomputed. It does not refit or select the checkpoint by a score.

2. **The missing fit retains the optimization recipe.** The diff preserves seed43 initialization/reseeding, actual DataLoader, loss and positive weights, AdamW groups, accumulation, clipping, GradScaler, six epochs and cosine6 horizon (lines 145–175). The strict-deterministic flag is explicitly false at lines 87–88 and checked again at completion. The unchanged precision helper still configures TF32/cuDNN; “non-deterministic” here means strict deterministic algorithms are disabled, not that every backend operation is non-deterministic. All r02 input hash entries are retained unchanged, and the new reuse artifacts are pinned.

3. **The new gradient contract is an actual declared change.** `first_update_comparison` retains the original four norm tolerances and their pass/fail diagnostic fields. `completion_update_check` instead requires current finite positive block norms and the original exact sampled parameter/max update (lines 68–73). The comparison is persisted before this new assertion at line 165. Full block gradients are checked for finiteness at the first update; later global gradient validity and zero skipped updates remain checked. This does not silently convert r02 into a successful run and does not claim identical gradient tensors or trajectories.

4. **Calibration and held evaluation remain staged.** Both final endpoints and raw hashes are written before reading calibration labels (lines 176–181); both calibration recipes and binary hashes precede held labels (lines 183–189). Config/input/checkpoint hashes are rechecked. Both historical same-seed three-epoch prediction files are pinned; their IDs are checked before fixed comparisons at lines 194–202. There is no score-based seed, epoch or threshold selection in the new completion runner. Source staging does not by itself prove that a human never inspected an external saved result, but no such selection is introduced here.

## Reporting limits that remain

The inherited **new seed43** checkpoint replay assertion permits raw maximum error `<=1e-6` (line 172), whereas **reused seed42** requires exactly zero (line 135). Binary replay is separately exact at calibration. A later claim that both raw replays were exact must be supported by observed `reload_max_abs == 0` for both records; successful execution alone does not establish that claim. This is a reporting limit, not a request to tighten or alter the live producer.

Likewise, a producer's checkpoint reload is not an independent numerical audit. The source's `completion_provenance` describes a separate inference execution; report independence only when an independent audit actually completes. The three read test definitions cover the revised diagnostic acceptance, rejection of invalid gradients/changed sampled update, and reuse metadata rejection. They do not independently verify full CUDA training, all image/order contracts or the final metric.

Historical controls and the reused development fold remain historical. This is a fixed two-seed **duration plus cosine-schedule** comparison, not a pure update-count effect, exact optimizer continuation, pristine holdout or production gain. Preserve both contrasts and the original failed r02 record. The source review adds no rationale for an epoch sweep or automatic full refit; the current CPU distillation experiment remains the parallel priority.
