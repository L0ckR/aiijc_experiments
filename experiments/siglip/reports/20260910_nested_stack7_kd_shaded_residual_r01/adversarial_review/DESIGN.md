# KD plus shaded residual: pre-result decision design

2026-09-10. Independent review of the specified experiment, original KD outcomes, the earlier shaded-residual decision and the existing branch implementation. The new producer/config was not yet present during the filesystem read. This is a **planned-design review**, not a claim that its implementation, fits or audit have passed. No execution or shared/source edits.

**Decision: the fixed 3outer×2seed×zero/shaded comparison is justified. Its primary reference must remain the exact original SigLIP-KD procedure. It can demonstrate a useful joint model, but cannot by itself isolate the information value of shading from added trainable capacity and changed joint optimization. A third capacity-only experiment is not required for this bounded candidate decision.**

## The meaningful contrast

The original audited control is `20260910_nested_stack7_distill_r01/output/results.json`, `pooled_outer_held.seed{42,43}.stack7_kd.score.score`: **13.921632/13.865476**. These are the targets for zero-arm reproduction. Hard-only, permuted-teacher and old DINO+SigLIP BCE outputs are not substitutes for that stronger reference.

The proposed treatment preserves the raw SigLIP input, dev-fitted geometry, original initialization and40epoch orders, dropout sequence, optimizer and fixed KD loss/teacher. Its added branch uses per-view L2-normalized2048-dimensional shaded CLIP features, a256-dimensional projection, mean/max/std pooling and a zero-initialized11-logit output without additional dropout. Both paths learn jointly. No teacher is used at inference.

This changes both the accessible representation and effective capacity. It also changes gradients through the common loss and global clipping. Therefore a positive full-score contrast supports **this representation-plus-residual training recipe**, not proof that shading alone explains a score gap, that SigLIP lacks a particular physical modality, or that the extra parameters were irrelevant. The source is an existing rendered/encoded representation, not new independently measured mesh data.

The model has **one jointly trained11-output classifier and two frozen visual encoders**. It is not a posthoc output blend, but it also is not the same single-encoder student compressed from Stack7. Preserve that inference-cost distinction in the card and final conclusions.

## Concrete control requirements

- Reuse only the branch architecture from `src/shaded_clip_residual_head.py`. That historical class wraps `PointNeXtLocalResidualHead`; importing its entire baseline would silently replace the required SigLIP-KD model. The new base must be the exact original `FrozenViewHeadV2` with its original state/input interface.
- `fork_rng` protects initialization RNG, not every subsequent control operation. The zero arm should bypass the branch so its unused parameters have no gradients, rather than introducing zero gradients into the global clipping reduction. Preserve the base dropout stream and training-helper semantics. In the enabled arm, a zero final projection intentionally gives its earlier branch projection zero gradient on the first update; later updates should make it trainable. That initial zero is not a learning failure.
- Retain original SigLIP scaling and geometry; normalize only the new CLIP input as declared. Use one full CLIP cache with checked object/view ordering for every outer partition. Do not join a separately normalized zero vector into the original LayerNorm, refit geometry on cal/held, or substitute the unsuccessful quality-weighted KD supervision.
- Start from the **original random initial heads**, not the completed KD40 endpoints, if both arms run the stated40epochs against original controls. Continuing from completed endpoints would be a different training-duration experiment.

Root's twelve-fit choice gives six explicit zero regressions plus six candidates. It is reasonable here as a check of the actual new wrapper/training path. It does not imply that every future residual needs another complete historical-control refit. The ordinary exact replay and artifact checks should suffice; no additional historical gradient-scalar gate is requested.

## Decisive predeclared evaluation rules

1. **Control validity first.** Each zero arm's raw predictions and final calibrated binaries must reproduce its original KD reference under the same CPU/batching protocol. If the zero arm shifts, comparisons against that weakened or altered zero do not establish improvement over current KD. Diagnose that discrepancy separately; do not promote the shaded arm because it beats an invalid reference.
2. **Freeze the complete comparison.** All12 models and raw/replay outputs precede calibration, then all12 recipes/binaries precede held metrics. Match the original per-outer split, calibration function and ID ordering. Cal/held labels from a different outer must never become this student's teacher or training inputs.
3. **One primary endpoint.** Report shaded−zero pooled full11 score over all8964 original outer-held IDs separately for seeds42/43. Both point estimates must be positive to retain the full recipe for further allocation. A mixed/non-positive outcome stops escalation of this exact recipe. No seed, fold, threshold, residual-strength or defect-subset rescue is part of this experiment.
4. **Effect strength remains distinct from the sign gate.** Show every outer's quality/defect contributions, raw/reconciled AP, quality confusion counts and conditional paired intervals. Two tiny positive estimates or intervals crossing zero do not establish a stable material gain merely because the sign criterion passes. Conditional intervals do not account for the project's repeated validation use or additional inference cost. Retaining a candidate is not automatic refit/submission promotion.

If the full recipe fails but some defect contributions remain positive, preserve those exact observations and artifacts without silently changing the endpoint to a defect splice. Conversely, a small negative does not prove the representation universally harmful. The earlier shaded frozen5890 result—full **+0.251957/−0.000769**, defect points **+0.121753/+0.067908**—remains a stopped old recipe with useful partial evidence, not an erased experiment or a prior successful full-model promotion.

The ongoing GPU SigLIP adaptation remains independent. This CPU contrast should neither change its fixed supervision midway nor create a branch-width/loss grid. No implementation PASS, measured new score or further review round is asserted here.
