# Textness / diagram morphology screen

Completed, rejected: fixed morphology signals reduced challenge score in
both matched seeds. CPU extraction and all four heads took **123.32 s**.

| Seed | Zero-feature control | Morphology features | Score delta |
| --- | ---: | ---: | ---: |
| 42 | 13.318623 | 13.304446 | -0.014177 |
| 43 | 13.671734 | 13.566462 | -0.105272 |
| Mean | 13.495178 | 13.435454 | **-0.059724** |

Primary measurements: `results.json`, each row's `metrics.score`;
decision: `decision.json:mean_delta`, `advance=false`. Saved NPZ predictions
were independently recalculated with the recorded calibration and exactly
reproduced all four metric dictionaries.

The report proposes OCR text area, diagram/line density, repeated cubes,
support-like components and semantic prompt similarities. This run evaluates
only inexpensive **morphology proxies**: stroke-width distribution, horizontal
and vertical lines, character-like/square/tall component area, repeated
component heights and horizontal alignment. No text is recognized or decoded.
Actual OCR and text-encoder semantic prompts remain untested. The available
timm SigLIP snapshot contains image weights only; a matching text tower and
tokenizer are not locally available.

Each original render is divided into its existing six views, resized to
96×96; 13 morphology measurements per view are pooled by mean/std/min/max
to 52 features (`feature_names.json`). The operations use PIL, numpy and scipy.
Existing supplied morphology statistics cover occupancy, connected-component
count, compactness, silhouettes and normal gradients, but not these stroke,
axis-line and component-alignment measurements.

Protocol: cached frozen SigLIP 6×2304 plus the existing 408 selected geometry
features, train=1553/fold2, calibration=500/fold1, screen=1021/fold1. Fold0
excluded; IDs exactly match the historical manifest. Existing geometry
preprocessing provenance is `scripts/single19_sam_gate.py:57-60`; new feature
standardization is fit on train only. The screen has been reused historically
and is a development screen, not pristine independent confirmation.

The matched head adds a 52→32→11 residual MLP with a zero-initialized output
layer. Both arms allocate identical parameters and preserve the backbone-head
initialization/RNG; the control receives zero morphology features. Thus the
test measures content in the new weak signals, against an equally parameterized
control. Fixed seeds42/43, batch64, AdamW .0005, weight decay .01, 8 final epochs,
cosine schedule, metric-weighted BCE. No screen-based epoch or recipe selection.
Thresholds and quality rule are fit only on the 500 calibration rows.

Quality AP improved by +0.000526/+0.000765; abstract/simple AP also increased
slightly, but those changes do not yield a consistent F1 gain. Abstract F1:
0.688525→0.675079 and0.680412→0.684932; simple F1:0.745020→0.746562
and0.735238→0.735238. Full details are in `target_details.json`. The predefined
promotion gate requires mean score delta≥0.15, positive in both seeds and
nondecreasing quality AP, so this recipe is not advanced.

Two targeted checks passed: empty-mask/geometry-alignment behavior and
initial residual invariance/nonzero trainable output gradients. `.venv` has
no pytest, so the test functions were invoked directly with Python.

Runner: `scripts/screen_textness_morphology.py`; tests:
`tests/test_textness_morphology.py`; exact command: `command.txt`.
Weights: `experiments/siglip/models/20260907_textness_morphology_screen_r01/`.
Preparation/completion metadata: `experiment.json`. Central registration is
owned by the parent task to avoid concurrent document edits.

The preceding report item, label-specific six-view attention, was already
implemented and tested; see `attention_duplicate_audit.md` for direct code
evidence and the historical query-head/MIL/dense primary results.
