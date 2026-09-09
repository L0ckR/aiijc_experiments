# Visual information audit after stack7 refit

This is posthoc descriptive analysis of **8964 nested OOF predictions**, not a new validation score or a test-label audit. Twenty-four unique cases were selected before inspection: four most confident quality false positives, four false negatives, and four errors for each of the four largest support-weighted remaining defect F1 gaps. Ties use item ID. This selection deliberately shows extremes and cannot estimate the prevalence of any visual failure mode.

## What the actual models consume

The organizer PNGs contain six normal-map views, with a white background. Their colors encode surface orientation; they are not ordinary colored photographs or texture renders. `src/data.py:40` divides the contact sheet into six approximately square row-major tiles. `scripts/refit_seven_gpu_producer.py:170` uses this same dataset through the strict wrapper. The validated recipe uses SigLIP384, DINO336, ConvNeXt224/320. The stronger ViTs reduce each view to pooled/CLS plus spatial-token mean (`src/dino_stat_net.py:29`); ConvNeXt reduces to a global vector before learned view attention (`src/model.py:33`). None of the final stack7 image producers consumes the separately rendered twelve-view cache.

There is **no evidence here that textures should be removed**: the inspected input already displays normals. A projected foreground area is not surface coverage: a large silhouette can hide interior intersections and a thin silhouette can be a correct side view of a good planar object.

## Observed cases (not relabeling decisions)

All four pages `cases_1.png`–`cases_4.png` were opened with the image inspection tool.

- Quality false positives include visually clean CAD-like parts: `fa83b228-46e9-4822-aa1a-6c372add36bf` has a lowpoly label, `32983d5a-3bcc-4f34-9df7-c54fccf7e411` noisy, and `2f14baf4-442e-4fd7-9af8-240e6e42bb49` intersection/open. Their appearance alone does not disprove the recorded mesh defects. A smooth normal render can conceal triangulation; intersections may be internal.
- Quality false negatives include a cut-out plate `9a40e408-9323-4aad-8b3e-33280960b3d9`, a butterfly-like planar shape `8157868a-0e6f-45b3-b65a-aa6c178e8cf1`, and the extruded text `c4875791-c405-474c-b165-32584c03ba62`. All have only quality positive in the saved labels. Thin side views, holes or separate strokes are therefore insufficient reasons to reject an object. These examples motivate checking the intended meaning of simple/set/open with object semantics, not automatically correcting annotations.
- `simple` false negatives include a detailed house `65080ae6-3347-4f63-be16-9cac2723a8dc` and elaborate objects with multiple other defects. The label does not reduce to low visible detail. A larger encoder cannot by itself resolve an unexamined annotation criterion.
- Several `open` false negatives show visible incomplete scanned geometry, e.g. `16664288-f5aa-410f-8a0e-6d3b2134d163` and `92e22f80-49e9-4a4d-8041-63ca14fb0df1`; another is a shoe `6196a1c4-a7bc-4909-bb3d-28fba445df8f` with an intentional opening. Thus both visible failure and context-dependent openings occur among the selected errors. More camera directions is not a universal explanation.

The four selected defect groups are simple, lowpoly, noisy, open. Their **remaining support-weighted F1 gaps to a perfect classifier**, computed from saved predictions, are respectively 0.536622, 0.404053, 0.394749, 0.392028 score points. These are descriptive decomposition terms, not achievable gains or independently validated improvements.

## Prior experiments that rule out claiming novelty

- `experiments/image_backbones/reports/20260907_dino_twelve_view_screen_r01/results.json` really compares six against twelve views: seed42 13.057797→12.721112; seed43 13.104904→13.285665. The direction is inconsistent and these are older 1021-row screen results, not current nested-stack scores.
- `experiments/siglip/reports/20260908_siglip_spatial_adaptation_screen_r01/results.json`: global plus 8×8 spatial tokens, frozen versus last4 LoRA gives 13.364303→13.641513 and 13.417219→13.349408. This is not an untried generic dense-patch solution.
- `ANALYSIS.md:559` records four 75% crops and a matched512-vs384 experiment with only +0.009062. Generic cropping/resolution should not be repackaged as new evidence.
- `ANALYSIS.md:547` and `experiments/geometry/reports/20260907_flat_smooth_lowpoly_probe_r03/README.md` document flat/smooth normal diagnostics, with the expanded96+96 probe weakening to AUC0.661296/AP0.576163. Flat normals alone are not a new demonstrated fix.

## One concrete next contrast, after clarifying defect definitions

A **localized topology overlay paired with the same six normal views**, using mesh boundary/nonmanifold edges instead of additional camera angles, is a bounded way to test information that a smooth visible surface can hide. Compare identical normal-only and normal+topology-mask branches, identical backbone/training IDs/init/budget, and separate cal-only calibration; include the existing scalar boundary features in BOTH arms. The difference then tests localization/context rather than newly adding already available topology counts. Keep quality and other defect outputs fixed for a predefined open specialist evaluation. Preserve intentional openings such as the shoe and thin extruded text among error-review examples; no posthoc label rewriting.

Existing scalar boundary/loop/orientation extraction is in `src/surface_boundary_features.py`; geometryv2 already fixes full topology. A bounded search of ANALYSIS and the named image/geometry reports found no completed image-overlay experiment, but this is not a claim that every historical file was exhaustively searched. First ensure camera/mesh projection alignment, visibility/occlusion handling, exact vertex welding policy, and known geometry validity flags. Incorrect projection would make this contrast uninterpretable. This audit establishes motivation only, with **no promised score gain**.

## Occupancy correction

Initial r01 `maxRGB>8` counted the white background and produced invalid all-one occupancies. Those original artifacts are preserved, explicitly rejected in `MASK_CORRECTION.md`, and must not be used as evidence. The separately pinned r02 uses fixed distance from white `max(255-RGB)>8`, chosen from actual image inspection without fitting labels. Its results live in `white_background_r02/`; image selection is unchanged. Even the corrected mask is a pixel proxy rather than visibility or geometric surface coverage.

## Actual corrected occupancy

All measured sheets (the512 deterministically sampled IDs plus selected errors) are1536×1024, i.e. six512×512 tiles, and all sampled upper-left corners are white255/255/255. Across3072 sampled views, foreground occupancy median is21.85%, quartiles11.12%/38.16%, and5th/95th percentiles2.55%/64.73%. There are48/3072 views below1% occupancy, affecting20/512 objects (3.91%). This establishes occasional sparse projections, not a widespread empty-input failure. Per-view mean occupancies are26.59%,23.27%,26.00%,23.37%,29.87%,29.87%.

Crucially **none of the eight selected quality FP/FN cases has a view below1% occupancy**. The good extruded-text false negative has side views6.2% occupancy but clear readable front/back images; the butterfly false negative has11–46% per-view occupancy. In this small, confidence-selected set, missing foreground alone cannot explain the quality errors. We did not compute population-level occupancy-error associations or infer annotation correctness.
