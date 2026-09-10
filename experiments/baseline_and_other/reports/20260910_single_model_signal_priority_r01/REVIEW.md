# One remaining bounded CPU signal question

2026-09-10. Independent read-only review of the registry, primary local results, source and cache availability. No model or calibration fit, inference, GPU work or label analysis was performed. This is a priority recommendation, not a registered/executed experiment.

**Decision: retain one narrowly defined CPU trial: add the existing shaded CLIP representation to the current joint DINO+SigLIP+geometry classifier through an additive logit residual while exactly preserving its sham baseline.** Do not restart a general head/weight/pooling search. There is no evidence that this trial, or another small architectural ablation, can close the roughly five-point gap between the best historical comparable single-model measurements and19. Existing inexpensive methods are not mathematically exhausted, but the evidence no longer supports treating arbitrary new head variants as the main large-gain strategy.

## Why this question remains, and why its old positive result was insufficient

The registry classifies the historical CLIP+SigLIP artifacts under `ensembles`, but they actually train **one joint11-output head on two frozen representations**, not prediction averaging. Primary `results.json` and `manifest.json` in `experiments/ensembles/reports/clip_siglip_joint_normalized{,_extra}` and matching `_control{,_extra}` show:

| Seed | Normalized CLIP+SigLIP | Same-width zero-CLIP | Difference |
|---|---:|---:|---:|
|42|13.839345|13.494898|+0.344447|
|43|13.954284|13.378551|+0.575733|
|44|13.769286|13.423037|+0.346249|
|45|13.938316|13.394957|+0.543359|

Both quality and defect terms improve in these four comparisons. However, zero padding and standardizing the combined representation weakened the control; this is not a demonstrated gain of0.34–0.58 over the strongest single model. The same historical report explicitly records the expanded comparison: joint `13.759991/13.823993` versus standalone shaded CLIP `13.735615/13.820141`, mean difference only`+0.014114`, conditional95%CI `[−0.257559,+0.285079]` (`reports/screen_update_20260906.md:87` and `:113`). Ignoring this result would repeat the same weak-control mistake as selecting PointNeXt by local−mean when mean itself degraded.

The unclosed question is **conditional value of the shaded representation alongside the current DINO+SigLIP input**, using a baseline that keeps its original information and normalization. I found no completed exact version of that contrast in the registry/local reports searched. This is a bounded search conclusion, not a claim that no undocumented experiment exists. The old experiments concatenated CLIP and SigLIP before a shared projection; the newer component/PointNeXt heads use DINO+SigLIP and other auxiliary sources. Do not call CLIP+SigLIP itself a new idea.

The relevant frozen arrays already exist: `data/clip_l224_shaded_full/train.npy` is8964×6×2048 float16; `data/siglip2_so400m384/train.npy` is8964×6×2304; `data/dinov2_b336/train.npy` is8964×6×1536. I checked shapes and completion metadata, not full-file replay parity. The CLIP input uses `normal_shading=true`,224pixels and frozen `vit_large_patch14_clip_224.openai` according to its cache config: this tests an existing rendering/encoder representation jointly, not a pure shading effect. Historical compact/expanded extraction used different `view_batch_size` values, so caches must not be silently spliced. The full8964 cache allows a later frozen extension without another GPU extraction.

## The single proposed trial

After discussion with root, the final recommendation is **two arms × two seeds**, provided the sham reproduces the existing baseline exactly. Use current fixed train1553/cal500/screen1021 IDs, seeds42/43, one joint11-output classifier, existing cleaned geometry, fixed40epochs/B64 and the same currently used BCE/optimizer recipe. No loss/HPO/epoch sweep:

1. **Current DINO+SigLIP+geometry sham.** Preserve its exact visual/geometry inputs and preprocessing. Construct the base before the new branch, restore the CPU Torch RNG state after branch initialization, and use `baseline_logits + 0 * residual`. The branch is present in both arms and has no dropout.
2. **Same model plus shaded CLIP.** Independently standardize CLIP channels using train IDs only, use a fixed view-aggregation/projection recipe and a zero-initialized final linear layer producing11 corrections, and return `baseline_logits + residual`. Train the base and branch jointly using the same orders and initialization as the sham. Do not concatenate zero CLIP channels into the baseline LayerNorm, re-standardize existing inputs, or replace its base representation.

This is one jointly trained11-output model with an **additive logit correction**. It must not be described as feature fusion before a shared final linear layer or as an explicit test of intermodal interactions. Branch capacity and the source change together; a positive result establishes the value of that source-plus-branch recipe, not information-theoretic novelty of CLIP alone. Zero-initializing the last branch layer intentionally gives zero gradients to its earlier projection on the first update; subsequent gradients should become available. That expected first-step behavior is not a failed-learning symptom.

Exact-zero output/gradient tests and the sham's raw/binary replay against the historical baseline under identical class/CPU configuration must show that the base is preserved. If exact historical replay is unavailable, a new natural baseline is required as a third arm; an unexplained shifted sham cannot serve as the only reference. All branches use the same selected cache row IDs; use one full CLIP cache consistently for all splits, or establish numerical parity before extending a compact-cache model. Save all four checkpoints, scalers and raw predictions before calibration, then all recipes/binaries before held scoring. Historical screen scripts saved probabilities but no model checkpoints (`scripts/screen_feature_ideas.py:452`), so those old CLIP scores cannot substitute for current reproducible controls.

My initial draft included a standalone CLIP third reference. It is not required for the narrower incremental question once the sham reproduces DINO+SigLIP exactly. Omitting it limits the claim: even a successful residual would not establish that this fusion outperforms standalone shaded CLIP. This retains the lesson of the earlier weak-control finding without adding another fit pair merely for completeness.

The four-fit scope should remain minutes of CPU work rather than another feature-extraction campaign; that is a planning expectation, not a measured runtime for this design. Run after the already prepared no-fit warm-head control; do not preempt the active duration GPU experiment.

The primary endpoint is full11 score of arm2 versus the verified sham in both seeds. If it fails to improve both seeds, stop this exact residual branch. Keep measured block-level positives without promoting a selected defect subset. If positive, one already-cacheable frozen5890 evaluation of all four models/recipes is the next confirmation step; no extra training or threshold rescue is allowed by this screen result. No full5461 training escalation precedes that extension. Reused1021/5890 populations remain development evidence, and conditional bootstrap intervals do not account for the full experiment search. Positive screen evidence alone does not authorize a full refit or claim19/LB improvement.

## Why another arbitrary CPU architecture is lower priority

Several superficially new suggestions already have direct counterevidence:

- Structured label-powerset learning exists in `scripts/single19_head_joint.py`. Expanded four-seed joint-minus-independent full-score deltas are approximately `+0.190635,−0.126731,+0.001290,+0.151738` (`reports/single19_head_joint_expanded/results.json`); it is mixed, not an untried way to enforce quality/defect relations.
- Learned cross-view covariance lost `−0.282871/−0.172836` (`reports/single19_view_pool/README.md`). Geometry/visual interaction gates expanded to only mean`+0.026267`,2/4positive (`reports/single19_visual_geo_gate_expanded/README.md`). Geometry FiLM also already exists and is mixed in its actual results.
- Adjacency-aware mesh tokens averaged only`+0.019005` versus zero, CI spanning0 (`reports/single19_topology_gate/README.md`). Aligned conditional patch maps equalled their shuffled-map control and lost to zero (`experiments/dino/reports/20260907_dino_conditional_patchmaps_screen_r01/README.md:3`). New edge overlays gave`+0.031421/−0.057262`, with lowpoly/open F1 worse in both seeds (`experiments/dino/reports/20260910_localized_edge_dino_screen_r01/REPORT.md:9`).
- Nonlinear supervised compression beat PCA by`+0.200159`, but its13.109431 remained below the earlier raw-input CatBoost13.274512 (`experiments/tabular/reports/20260907_supervised_mlp_catboost_screen_r01/README.md`). It does not support discarding the raw representation for yet another bottleneck.

These observations reject specific implementations, not all CPU models or all geometry information. Together with the recent PointNeXt and SupCon transfer results, they argue against spending another turn producing many weak controls merely because they are cheap. If the bounded shaded-source fusion and the active duration/warm comparison fail, shift the next material budget to **new or better-preserved visual information with an explicit matched input control**, rather than another reshuffling of the same global vectors. Do not claim that new visual information is mathematically necessary: that stronger conclusion is not established by this inventory.
