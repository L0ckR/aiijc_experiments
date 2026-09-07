# Independent sampler and matched-head source review

Verdict: source protocol PASS for the intended global-area local-feature correction. No running source, configuration, cache or model was changed; no fitting or additional dataset score was executed by this review.

## Global-area sampling and normalization

`src/stat_features_v2.py:24–39` reproduces the legacy finite/integer/index validation and bounding-box normalization over finite vertices. Faces are retained globally after filtering; there is no50000-face subset on this path. `42–49` calculates every retained face double-area in chunks. At63–71, the probability vector spans all globally retained nondegenerate faces, with probability proportional to double-area (equivalent to area). The reflection of uniform uv points into the unit triangle at72–76 gives uniform within-triangle barycentric sampling. Thus the specific pre-cap area-bias bug is removed for local surface points.

The nondegeneracy cutoff remains normalized double-area>1e-12, matching legacy; the claim is global sampling over this accepted surface, not over arbitrarily tiny triangles. Normalization includes unused finite vertices just as legacy did, so isolated extrema can affect scale; that is a preserved control choice, not a newly corrected issue. Global shifts/uniform scaling are normalized in the ordinary finite regime; extreme floating-point overflow is not separately guaranteed.

`80–103` retains the same local covariance definitions:4096 points, first1024 queries, neighbor sizes8/24/64, the same spectral quantities and distribution summaries. `106–116` retains legacy nonlocal descriptors intentionally, replacing local_* only. This does not repair legacy triangle-distribution sampling or topology; those are separate versioned issues. Its `except ValueError:return legacy` is a fallback for unavailable valid/nondegenerate surface, not a proof that every returned object used v2. A future general-purpose exporter should preserve an explicit sampler-availability flag; current cache resource audits must remain the evidence for which objects were successfully extracted. No new runtime failure was observed by this read-only review.

## Matched feature comparison

`benchmark_stat_global_area_v2.py:32–35` uses the exact3074 manifest order and checks the v2 ID sequence, finiteness, and357 unique local feature names. Legacy and new local matrices use the same sorted canonical names; the nonlocal numeric/render matrix is copied identically for all arms. The no-local arm has the same nominal width with zero357 columns. This is a matched local-block ablation, not a comparison against actual production SigLIP/DINO/stat10 quality.

The affected rule at41 is legacy tri_sampled>0. Legacy `src/stat_features.py:38,45–46` sets that flag after validity filtering for more than50000 valid faces, exactly when its face cap is applied. At42 the new local block is replaced by exact legacy values for unaffected rows, excluding small-mesh barycentric-arithmetic roundoff from this contrast. The rule is geometry-only, not chosen from targets. This precisely tests the affected population while retaining a common trained model across all rows.

Medians at37–39 fit only train1553. Models at48–49 fit only train1553 with fixed300 trees/depth6 and fixed seeds. Quality/defect calibration fits only cal500; screen1021 is used for reporting, not early stopping or parameter selection in this source. No label leakage into sampler, normalization, affected flag or feature-name alignment was found. Reading all labels into memory is distinct from fitting: the relevant fit calls receive only the declared partitions.

## Interpretation limits

- Two model seeds share the same sampled feature cache, train/cal/screen and geometry rule. They are not independent sampling replications or independent datasets.
- For affected objects, fixing the sampler changes both the sampling distribution and the realized point set/RNG consumption. A positive/negative delta is a test of this corrected deterministic cache, not an isolated estimate of distribution bias excluding Monte Carlo variance. Additional cache seeds would be a separate experiment, not an implicit property of this run.
- Fixed CatBoost capacity and v2 threshold calibration are equal across arms. Zero columns can change CatBoost's effective candidate-feature set, so the strongest causal sampler contrast is global_area_local versus legacy_local; no_local provides broader feature-utility context.
- The old production stat selection omitted local_* features. Success here reopens their utility; it does not establish production blending gain until compared against the actual frozen production control.
- Screen1021 is reused development data. Conditional bootstrap fixes these learned predictions/calibration and does not account for recipe selection or historical reuse. No leaderboard claim or19+ inference follows.
- Current source verifies input hashes at startup and records hashes at completion, but does not explicitly compare all end hashes with their original expected values. Immutable inputs are therefore an execution prerequisite; report this as a provenance guard limitation, not evidence that a mutation occurred.

The active recipe should finish unchanged. Preserve the measured per-label/AP and paired results regardless of sign; decide any next fold/production confirmation separately after completion.
