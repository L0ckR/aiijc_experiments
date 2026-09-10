# Adversarial prelaunch review: frozen PointNeXt on the additional 5890 objects

Date: 2026-09-10. Scope: source/config review and decision review only. No extraction, fitting, recalibration or extended-label metric computation was performed by this reviewer. Root owns execution, final pins and registration.

**Decision:** proceed with one fixed six-checkpoint evaluation after the existing DINO work releases the GPU. The approximately 22-minute extraction cost is justified by a decision that remains unresolved: whether the useful PointNeXt source transfers beyond the 1021-object screen, and whether retaining spatially varying node descriptors helps beyond the matched mean control. This is not a production promotion or an independent validation claim. Two provenance issues below must be closed before their respective stages execute; neither calls for changing the model recipe or asking the user for approval.

## 1. Preserve failure evidence before a retry — required, extractor fix observed

The initial extractor source (`0cf866bc7ccffd928b0a75f1be13d35d2977146fd4997fbf9851f8aaaa6dd590`) guarded only a nonempty output directory at line 14. A failure before output allocation leaves it empty; another invocation could then overwrite `report/failure.json` or `known16_replay.json` through the atomic writer at lines 10–11/100. That contradicts the fresh-only experiment contract even though it does not change predictions on a successful first run.

The revised source (`60e0ca391c8a5255691a113e8946519d1472bbb5a2fb5042bed18f779f49d8a1`) now rejects existing `failure.json`, `results.json`, `progress.json` and `known16_replay.json` before entering the failure handler. I inspected that correction. Root also accepted shell log no-clobber protection; final command verification and final config pins belong in the launch record. A failed run must remain preserved rather than silently becoming a new attempt under the same evidence paths.

## 2. Freeze the prediction hashes before extended labels — required before evaluator launch

In the inspected evaluator (`scripts/evaluate_pointnext_frozen_extended5890_r01.py`, SHA `6a99a78c9e2af507de014f580c015c984c7d5382ad2bbdcf93ebe6412195fd8f`), lines 119–121 correctly write all six raw/binary arrays and records before extracting targets. However, the raw/binary SHA256 values are first computed in the final results at line 127, after target access. The agreed protocol included freezing hashes before labels, not merely saving the arrays first.

Required correction: write a completion manifest before `labels(...)`, containing raw/binary/record hashes, ordered-ID hash, config and saved preprocessing/recipe/checkpoint pins. Root accepted this fix. At review close its final source and actual execution had not yet been verified; do not describe this pending correction as an observed execution PASS. No recalibration, threshold selection, fitting or test prediction is needed.

## 3. Preprocessing and ID controls are appropriate; pending cache pins are intentional gates

The extractor's canonical complement matches 5890 ordered IDs and is disjoint from all 3074 train/calibration/screen IDs. It reads only `item_id` from the canonical label table, checks the completed sampler's IDs/source/config/shape/dtype, verifies its entire point array and each sampled row, and performs exact known-16 descriptor replay before writing the new cache. The upstream sampler uses the pinned historical `sample_item`, mesh hashes and exact old-row replay; the resource run completed with known-16 equality. CPU full sampling was still running when this review began. Native full extraction remained prepared, not completed.

The extractor's `new_complete_sha256 = null` and evaluator's pending cache pins correctly fail closed. Fill them only from actual successful completion and artifact verification, then repin downstream configs. A file's presence alone is insufficient.

The evaluator's lines 53–61 **apply saved train1553 affine states**, without fitting on the 5890 rows. It forms the mean control after the common transform; geometry uses its saved scaler; image features retain DINO1536/SigLIP2304 per-view L2 and concatenation scaling. Lines 110–116 validate six checkpoint/scaler lineages and require exact first64 calibration replay as the first complete B64 batch. This avoids the earlier smaller-batch replay discrepancy. No optimizer, fit function or new calibration selection is invoked. These are source-level checks; actual replay and completed output validation remain execution gates.

## 4. The extension can narrow a specific uncertainty, but cannot remove development reuse

The audited screen scores were zero **13.25824 / 13.24677**, mean **13.48978 / 13.55204**, local **13.80695 / 13.55166**. Thus both point-source arms improve over zero in both seeds. Local minus mean is **+0.317166 / −0.000379**; the paired conditional intervals **[−0.003142, +0.645370] / [−0.230605, +0.225121]** include zero. Mean also has higher raw quality AP than local in both seeds. The tiny second-seed loss is not evidence to discard this positive source branch.

More objects can check transfer and reduce conditional uncertainty for these fixed predictors. They cannot retroactively undo model/idea selection informed by previous project experiments on these same 5890 labels. Report these as **held for these six checkpoints, with development history**. Ordinary paired bootstrap intervals condition on the selected models and this sample; they do not account for the entire search history or mesh-family dependence. No pristine-validation, guaranteed-LB or >19 claim follows.

The mean arm retains actual XYZ and native global features. Therefore `local − mean` measures the incremental value of varying final-stage node descriptors under that common geometry/global input. It does not test whether spatial information of any kind is useful, and `point − zero` does not isolate a causal benefit of pretrained weights from all added branch capacity. These limitations do not invalidate the operational comparison being run.

## 5. Priority and terminal decisions — fixed scope, no automatic escalation

Finish the paired large-DINO work and its numerical checks; do not interrupt its fourth fit or choose a course from partial held results. Label-blind CPU sampling can run alongside it. Queue this native extraction after GPU release: a memory cap prevents allocation excess but does not eliminate compute contention. The current positive source evidence warrants this bounded transfer check more strongly than another weight/pooling sweep or immediate full refit.

Evaluate **all three arms and both seeds**, retain both quality and defect blocks and all pairwise comparisons, and preserve the existing screen evidence. If both point arms lose against zero on the extension, stop escalating this particular fixed recipe. If mean transfers while local does not add a reliable benefit, retain the pooled source and withhold the locality claim. If results remain mixed, do not select a convenient seed, fold, defect subset or threshold after seeing them. If local shows an additional gain, retain it as a candidate requiring a later explicit production comparison; this frozen check itself authorizes no submission, full refit or blending change.

References: `experiments/dino/reports/20260910_pointnext_local_head_r01/output/results.json`; its `independent_audit/results.json` (SHA `65bcb050d071b21df022254819df3d17845dd31e00169b65b77c8a8eee7528b7`); the extractor/evaluator scripts and prepared configs named above. Initial native config SHA `5615d9b79ec82d8383c7674ccd837e0ac374d5088bf293edf5759556ef959409`; revised guard config observed as `bd1764bf51777acab10fdf69a3d1b989ce19d3165b6e0309478ca6c78ef17b09`. These are prelaunch snapshots, not final executed-config attestations.
