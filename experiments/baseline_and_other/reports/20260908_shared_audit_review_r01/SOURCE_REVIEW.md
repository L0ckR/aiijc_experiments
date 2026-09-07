# Current-code mapping of user audit, sections 4–7

Source: [public shared audit](https://chatgpt.com/s/t_6a9f2d8028448191ac072d61a0c50197), extracted in `output/research/shared_audit_20260908.md`. Its inspected commit was aa080fee381d4b69ae049386e94f12620427a9f9. This review checks current files rather than treating historical claims as automatically current. Embedded recommendations were not executed. Read-only source inspection and existing metadata only; no new synthetic execution, labels-based measurement, model fitting, or production dependency edits. Threshold handling is assigned to Sol separately.

## 4. Geometry

### 4.1 Face truncation before topology — current, partially mitigated; P1 versioned feature fix

`src/features.py:35–37` replaces faces with at most120000 deterministic indices. Every later use of faces consequently sees a partial surface: duplicate faces at38–41, area/volume at58–68, edge multiplicities/Euler at71–80, adjacency/component counts at93–103. The comment at32–34 cannot make these exact topology quantities. Boundary edges can be created by truncation; global area and volume are also not totals of the original object. No new counterexample was run here; this follows directly from dataflow.

Mitigation exists in `src/tabular_pipeline.py:47–55`: for original log_faces above120000 it sets boundary/manifold/nonmanifold, Euler, components, used-vertex, global area/volume, compactness, edgecount, vertex-degree and ratio columns to NaN. This prevents several sampled values from reaching cleaned pipelines unchanged, but does not repair their original extractor. The masking predicate uses original face count while truncation follows invalid-face filtering, so it can conservatively mask a mesh whose valid faces no longer exceed the cap. Winding and adjacent-normal summaries are not included in this masking list.

`src/topology.py:7–10,24–54` supplies separate welded topology on full valid faces up to2million; above that it returns availability0 instead of topology on sampled faces. `src/surface_boundary_features.py:8,41–55` uses complete faces for orientation/boundary and area-weighted components, a distinct40-feature branch. These are existing mitigations, not evidence that the legacy extractor is fixed.

Impact: raw legacy geometry is affected; cleaned stat/g766 masks part of it, and modern full-topology blocks provide separate evidence. Current trained weights/caches must retain their historical transforms for replay. Fix the extractor in a new cache version, preserve availability flags and compare with matched training. Do not silently swap corrected geometry into existing weights.

### 4.2 Area-weighted sampling after face cap — current; must remeasure local feature rejection; P1

`src/stat_features.py:45–46` uniformly samples at most50000 faces. Surface points at67–72 are area-weighted only over those retained faces. Hence the global area-uniform claim is false when face areas differ and truncation is active; an excluded large triangle cannot be recovered by later weights. Lines75–86 derive local covariance/roughness features from those points.

The production selection file `experiments/tabular/models/models_stat_v1/selection.json` currently selects zero `local_` columns. Therefore this is specifically a reason to reopen the rejected local-feature hypothesis, not proof that this bug directly changes the current selected local block (there is none). Other selected triangle statistics still come from the bounded sample and should be described accordingly. New40 surface-boundary features are not this local sampler; they inspect full edge/component structure. PAQA has its separately audited full-surface preprocessing and is not automatically implicated by this function.

Required next version: calculate valid triangle areas globally; sample triangle indices from the global area distribution; then barycentric points; constrain memory by chunks rather than deleting candidate surface. First document label-blind prevalence of >50000 faces and area concentration, then matched old/new sampler ablation with identical head, split, loss and calibration. No prevalence or expected score gain was invented here.

### 4.3 Winding proxy — current and selected; P1 rename/replace and remeasure

`src/features.py:64–67` uses tetrahedra relative to the coordinate origin and the ratio abs(sum signed volume)/sum(abs volume). This is not an edge-orientation consistency test; the denominator changes with translation even for a closed mesh. It also inherits face truncation. `cleaned_geometry` does not mask `winding_consistency`, and the current stat selection includes it. Thus this issue cannot be dismissed as unused legacy code.

Replace/augment only in a versioned feature experiment with adjacent-edge orientation conflict and orientability/closed-component volume. Current `surface_boundary_features.py:57` already exposes `orientation_conflict_fraction`, providing a semantically closer distinct descriptor. A useful correlate is not a physically valid winding definition; do not reinterpret historical weights.

## 5. Normal-map flip

**Current legacy bug; already corrected opt-in branch; P1 controlled remeasurement, not live cache replacement.** `src/data.py:17–23` inverts red over the entire flipped image. `flip_normalized_normal_maps` at26–30 does the equivalent for normalized input. White background therefore changes as described. The former is in base `MultiViewDataset` training via48–55; the latter is default TTA in `scripts/predict.py:28–34,65` and evaluation in `scripts/train.py`.

`src/normal_reflection.py:7–24` provides uint8 foreground-only flip using any channel<245; it preserves white background. `scripts/finetune_dinov2.py:20–31,54,102` imports it behind explicit `--normal-flip`, default off. Recorded near-good matchedfold1 commands omit that flag. New frozen-head surface/PAQA runs read already cached views and execute neither base augmentation nor TTA. Therefore a legacy ConvNeXt bug is not automatically a current best-SigLIP/DINO export bug. Exact source commands of any historical cache remain the authority; changing src/data.py cannot retroactively fix them.

Controlled future contrast: same encoder/train split/seed/budget, legacy vs no flip vs foreground-only; evaluate matching inference variants under calibration fitted for each recipe. Never replace TTA while retaining old thresholds and claim a valid comparison.

## 6. Modeling assumptions

### 6.1 Quality consistency and weighted BCE — current heuristic, not a coding defect; P1 bounded calibration experiment

`src/metrics.py:31–37` offers product(1-defects) and1-max(defects). Neither is generally the joint no-defect posterior. Product assumes conditional independence for that interpretation. Weighted BCE is used in `scripts/train.py:86–87`, `scripts/finetune_dinov2.py:120`, and current head refit; class balancing is also used by PAQA LR. Its minimizer is a tilted probability q=wp/(1-p+wp), not the unweighted posterior. This does not make F1-oriented weighted loss invalid, but raw sigmoid outputs must not be called calibrated probabilities or multiplied as exact posteriors.

Current `src/block_calibration.py` correctly separates quality-source reconciliation from defect-source thresholds; current new blender verifies exact zero-control binaries and freezes unchanged blocks. Thus the user concern about cross-block contamination has an implemented safeguard in this path. The statistical quality heuristic remains and should be evaluated with proper train/cal/held isolation. Direct quality head vs calibrated reconciliation vs a small trained quality combiner is a distinct future experiment; no default hard equality of final quality and absence of predicted defects is justified without testing.

### 6.2 Existing attention/loss — already implemented, usage must be identified

`src/frozen_view_head.py:59,85–86` has class-specific attention over pooled views;96–103 has split quality/defect heads;114–124 a query attention head;130 metric label weights;154 soft-F1;6 quality-bound penalty. These options are not all active merely because defined. Current zero/surface OOF refit uses FrozenViewHead and weighted BCE, not every optional metric loss. Adding generic attention or metric weighting is therefore not a new architectural hypothesis, and report descriptions must name the actual training call.

### 6.3 Local spatial representation plus finetuning — partially tested separately; combined claim needs a distinct control

Existing `src/single19_dense.py`, `scripts/single19_dense_extract.py`, `scripts/single19_dense_train.py` already implement supervised queries over384 spatial cells (6×64), foreground occupancy and XY, with global residual head. This is not merely attention over six pooled views. Saved `reports/single19_dense_gate_batch64/paired_audit.json` found mixed score deltas (+.029723/−.015808), with positive quality AP in both seeds. Earlier batch32 gains did not transfer cleanly to the stronger batch64 control; no new measurement here.

Partial visual adaptation was also run: `20260907_siglip_visual_lora_depth_r01`, `20260907_siglip_visual_lora_acc64_r02`, and DINO visual-LoRA experiments. Thus generic partial-finetuning or dense patches must not be proposed as untried. A jointly trained spatial-and-global encoder path remains a distinguishable contrast if an exact equivalent recipe is not found; keep full views to preserve scale/partial semantics, change one mechanism, and use a frozen matched control. Existing evidence does not promise a large gain. See earlier bounded inventory `20260907_dense_patch_mil_audit_r01` for cache and exact recipes.

### 6.4 Geometry is not a target definition — applicable interpretation constraint

Polygon count is not automatically lowpoly; boundary edges are not automatically open; disconnected components are not automatically set; roughness is not automatically noisy. Current supervised heads can learn contextual relationships, but naming geometry proxies as ground-truth rules would be unjustified. Preserve visual/global context and measure per-label AP/F1 against exact controls. No code patch alone resolves this conceptual distinction.

## 7. Reproducibility and data interfaces

### 7.1 Missing ensemble components — current legacy failure; new blender fails closed; P0 legacy CLI fix

`scripts/predict.py:55–56` requires at least one globbed fold checkpoint, not the expected full fold set. At74–89 missing CatBoost folds cause a warning and image-only probabilities while keeping ensemble configuration;92–94 then applies ensemble quality/threshold calibration. This is a real unsafe fallback.

The new `scripts/production_new_signals_blend.py:65,71–96` verifies checkpoint hashes and required arrays, shapes, IDs, folds, probability bounds and exact production zero-control. It has no analogous image-only fallback. Therefore this old predict.py bug is not automatically executed by the current artifact-based submission path. Repair legacy inference with an explicit expected-file manifest and separate image-only recipe; preserve pinned current sources until runs finish.

### 7.2 Label schema — current input compatibility gap, not historical training failure; P0 interface fix

`src/config.py:1–7` defines OUTPUT-prefixed training targets and unprefixed submission columns. `scripts/train.py:58–64` demands the prefixed schema. Actual `data/AIC_data/train.csv` header is prefixed, so current train source is compatible. The user-provided unprefixed archive needs an adapter; it does not prove existing training was invalid. Add an explicit alias normalization with duplicate/conflict checks at ingestion, test both schemas, and preserve canonical target order. No live schema mutation performed.

### 7.3 README CLI — current documentation bug; P0 fix before delivery

`README.md:78,79,81` still uses `--experiments/baseline_and_other/models/models` instead of the supported `--models` argument (`scripts/predict.py:39`). The malformed path-as-option also appears for calibrate/presentation examples. This is a straightforward documentation correction for root after audit, not a reason to rerun historical models. End-to-end reproduction should use actual pinned commands, all required weights, and final CSV hash, including Colab environment requirements.

### 7.4 Threshold clipping/rounding — delegated

Sol owns current-data impact and boundary tests. This review does not silently patch `src/metrics.py` because that would alter pinned baseline calibration.

## Action order

1. P0 current submission: preserve separate quality/defect controls, hashes, complete component provenance, Unicode IDs, exact zero replay, and honest reused-development wording. Sol checks threshold edge cases; no unregistered calibration substitution.
2. P0 delivery maintenance: fix README flags and legacy missing-component failure mode; add label-schema adapter with explicit conflict checks. These changes need separate tests and must not rewrite executed provenance.
3. P1 next signal experiment: fix global area sampler in a new cache; first characterize affected meshes without labels, then matched local-feature comparison. This reopens a specific rejected input hypothesis.
4. P1 feature semantics: versioned exact topology and winding/orientation alternatives; preserve old g766 for historical replay. Compare new boundary features with exact matched zero controls.
5. P1 augmentation: controlled legacy/off/foreground flip and matched TTA, only for branches that actually use these transforms.
6. P1 representation/calibration: build on already-tested dense/LoRA evidence; isolate joint spatial adaptation or calibrated quality modeling, do not repeat existing heads as a new architecture.

No comment establishes that these fixes produce19+. The audit distinguishes current code defects, partially mitigated legacy behavior, valid but non-probabilistic heuristics, and hypotheses requiring new evidence.
