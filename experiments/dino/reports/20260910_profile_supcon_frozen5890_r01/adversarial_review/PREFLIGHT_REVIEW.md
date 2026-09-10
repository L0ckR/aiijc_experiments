# Adversarial preflight: SupCon frozen5890

2026-09-10. Read-only review of actual training source/results, frozen evaluator/config/card and retained PointNeXt evidence. No inference, fitting, recalibration or new held-label measurements by this reviewer. Only this review file was written.

**Decision:** one cached CPU evaluation of all four unchanged SupCon/BCE checkpoints is defensible as a cheap transfer check. It is not promotion of a stable defect improvement. The two concrete evaluator defects identified below were corrected in the source before this review closed. Final config/source pins and the normal launch checks remain the executor's responsibility; no additional user approval is needed.

## 1. “Stable defect gain” overstates the evidence — required wording correction

The completed screen result is:

| SupCon minus matched two-forward BCE | Seed42 | Seed43 |
|---|---:|---:|
| Total score | +0.143080 | −0.090984 |
| Quality contribution, points | +0.053504 | −0.179530 |
| Weighted defect contribution, points | +0.089577 | +0.088546 |

The independent audit is now completed (`status: passed`, result SHA `5d7f8c76e6a2511f19df4a0de345b48ec65dbb80eccd5ef162368622c99c13ae`), reporting exact1521-row replay for all four models and explicit correction of the producer's training-seed metadata. Its conditional total-score intervals are **[−0.207277,+0.491445] / [−0.432415,+0.260558]**. No separate defect-contribution interval was supplied in that result.

Correct claim: **positive weighted-defect F1 differences for both training seeds on the same reused1021-object screen; joint-score evidence remains mixed**. Seeds share training and evaluation objects and are not independent dataset replications. Similar defect point estimates do not prove transport or statistical stability. A support-weighted descriptive average of the existing per-defect raw AP deltas is only **+0.000275/+0.003834**; this is not a competition metric. Some rank signal is positive, but the evidence is too small to predict a substantial score jump.

The comparison metadata bug in the executed producer must remain documented: `paired_ci` overwrites `comparison.seed` with the bootstrap seed20260952/53. Do not rewrite the executed source/results. The independent audit correctly distinguishes training42/43 from bootstrap seeds; the new evaluator uses `training_seed`.

## 2. Two actual diagnostic bugs were found and resolved before execution

The initial frozen evaluator's lines92–98 imported depth4 DINO defects and replaced quality with SupCon quality. This tested the opposite block from the stated defect hypothesis. It also computed reconciled quality AP using DINO defect probabilities, although the frozen quality decision came from the SupCon model's own defects. Those were different decision/ranking quantities.

Root changed the diagnostic to **same-seed BCE final quality plus SupCon final ten defects**, removed DINO inputs and removed unsupported hybrid raw/reconciled AP claims. An intermediate version then constructed and rewrote the diagnostic frozen artifact *after* `y=labels(...)`, despite its comment saying before labels. I flagged that staging error immediately.

I inspected the corrected evaluator SHA **`9ae54636e21862c452a9c6cb577dba70112d92212f51741c5ac38cf77e1930b2`**: both diagnostic binaries are now formed at line97, the full binary artifact and hash manifest are written at100–101, and label extraction occurs at103. Post-label code checks raw/binary hashes instead of altering them. Diagnostic output is binary score only. Both objections are closed at source level; this is not a claim that extended inference has already run.

The main evaluator retains saved geometry normalization, DINO/SigLIP per-view L2 and concatenation scaling, exact canonical complement, source lineage and first64 calibration replay in an actual B64 forward. All four models and original recipes are used unchanged. No optimization or threshold fit is present.

## 3. The extra binary diagnostic is decomposition, not another successful experiment

With BCE quality held fixed, its score difference from BCE is identically

`10 × (weighted_defect_F1(SupCon) − weighted_defect_F1(BCE))`.

Thus a positive diagnostic score merely restates the defect block already reported; it does not supply independent evidence that the whole SupCon model improved. It is also a two-model construction, not the requested single eleven-output candidate. Keep joint-model results primary and label this output descriptive. Verify exact column provenance and the algebraic equality; do not select a seed or individual defects using5890 labels.

The move to5890 follows mixed1021 results and inspection of their decomposition. Freezing predictions before this run's label access is good practice, but does not make the research decision prospectively independent of prior outcomes. The5890 labels already have extensive project history. Report them as held for these checkpoints with development reuse, not pristine confirmation. Paired intervals condition on selected models and do not correct the full sequence of methods, seeds and label/block comparisons.

## 4. Cost supports one falsification check, not another tuning campaign

This extension requires only existing image/geometry caches and four CPU inference passes. It needs neither the approximately22-minute PointNeXt extraction nor GPU training, so its opportunity cost is relatively low. That is the main reason to continue despite mixed joint scores. It does not outrank the stronger large-DINO evidence or justify replacing the goal of improving a single model with a series of selective block demonstrations.

If the defect effect reverses or remains inconclusive on5890, close this particular fixed SupCon recipe without changing temperature, coefficient, epochs, calibration or splice. If only the defect block transfers, preserve that observation separately; a joint-model or production benefit is still unestablished. No automatic refit, blend, further cache extraction or submission follows from this check.

## 5. PointNeXt's negative transfer decision preserved the real positives

`ANALYSIS.md:27` retains the original local−zero **+0.548708/+0.304886** and mean−zero **+0.231542/+0.305265** screen results. `ANALYSIS.md:35` explicitly records the5890 reversal and says the earlier positives and caches are retained. The source and extended reports distinguish source value, locality and quality/defect contributions. I found no documentary erasure of the successful1021 result.

Stopping that particular PointNeXt recipe after local−zero **−0.050610/−0.264758** and mean−zero **−0.287538/−0.273680** is consistent with the predeclared transfer decision. It rejects escalation of the tested recipe, not the existence of its early positive result or all point-based approaches. The same standard must apply to SupCon: preserve favorable observations, but do not redefine an unsuccessful joint-model test as a promoted model by emphasizing one block.

Primary SupCon result SHA: `babf3a1f5a9417d5abdafeb849a06acf1830053e1ee0fa789b2ad9a7a4a01e09`. Paths: `experiments/dino/reports/20260910_profile_supcon_head_r01/output/results.json`, its `independent_audit/results.json`, `scripts/train_profile_supcon_head_r01.py`, `src/profile_supcon_head.py`, and `scripts/evaluate_profile_supcon_frozen5890_r01.py`. Final executed pins may supersede the reviewed prelaunch source snapshot and should be recorded without rewriting it as an execution attestation.
