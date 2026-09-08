# Metric, calibration, and stack review

Scope: current `src/metrics.py`, `src/calibration_thresholds.py`, `src/block_calibration.py`, `src/block_calibration_v2.py`, the frozen nested-seven r02 evaluator, and current production blend/export scripts. This is a read-only source audit; it did not stop active jobs, retrain a model, or select a new recipe.

## New concrete finding: reported quality AP uses the wrong score

**Severity:** medium for diagnostics and model interpretation; no effect on the saved binary predictions or official competition score.

Both reviewed reporting paths compute the quality decision by first reconciling direct quality with the ten defect scores, but compute quality AP from the unreconciled direct-quality column:

- `scripts/evaluate_nested_seven_stack_r02.py:135-139` applies `fit/apply_block_calibration_v2`, whose quality decision score is `enforce_quality_consistency(qh, alpha, rule)[:, -1]`, then stores `qh[:, 10]` in `raw`. Lines 147-150 report AP from that stored value.
- `scripts/production_new_signals_blend_v2.py:50-54,107-109` passes `q[:,10]` to `detail()`, although `crossfit_arm()` made each held quality decision from the fold recipe's reconciled score.

This is reachable. Recomputing only this diagnostic from the immutable `20260908_production_new_signals_blend_r02` sources and saved per-partition recipes gives:

| arm | reported direct-quality AP | AP of actual reconciled decision score | difference |
|---|---:|---:|---:|
| surface_def10 | 0.799178158 | 0.789720304 | -0.009457855 |
| surface_q10 | 0.799798919 | 0.790267947 | -0.009530972 |
| paqa_q10 | 0.792118124 | 0.790378167 | -0.001739956 |
| surface_both10 | 0.799798919 | 0.790267947 | -0.009530972 |
| surface_def10_paqa_q10 | 0.792118124 | 0.790378167 | -0.001739956 |
| zerohead_def10 | 0.799178158 | 0.789720304 | -0.009457855 |

The direct-quality AP is still a useful named diagnostic, but it must not be described as AP of the calibrated quality score. Future outputs should save and report both `direct_quality_ap` and `reconciled_quality_ap`, with reconciliation performed separately for every held partition using only that partition's fitted recipe. For nested-seven r02, this correction can be made after execution from the already saved `held_q` tensors and per-outer recipes without changing predictions.

## Checks that did not reveal a new score bug

- `competition_score()` matches the documented objective: positive-class quality F1 plus support-weighted F1 over the ten defect labels, each multiplied by 10. Independently optimizing each defect threshold is valid because true-label supports are fixed during a calibration fit.
- `optimize_f1_thresholds()` handles equal scores as indivisible groups, adjacent float64 values, and all-negative columns (including maximum probability 1) consistently with `>=` application. `block_calibration_v2` validates finite binary labels, probability ranges, recipe schema/version, target order, and separate quality/defect shapes.
- The legacy float32/clipped threshold defect remains reachable only in callers intentionally pinned to `src/block_calibration.py`/`src.metrics.py`, including the already executed production-new-signals r02. This is a previously documented compatibility limitation, not a new finding. The active nested-seven evaluator imports v2 and does not inherit it.
- Nested-seven r02 fits same-label LR on development inner-OOF only, fits separate block calibration on calibration only, and applies it once to outer held. Its pooled OOF score is the appropriate aggregate analogue of the official metric; per-outer scores are stability diagnostics rather than quantities that should be averaged into the official estimator. The bootstrap is correctly described as conditional on fixed models and folds.
- Current quality-only exporters copy the production defect binaries exactly or discard dummy defect outputs. No reviewed current exporter silently changes an allegedly frozen block.

## Required audit assertion after nested-seven completes

Recompute each saved binary tensor from its saved outer `held_q`, `held_d`, and recipe; verify exact equality. Separately reconstruct the reconciled quality score for AP. Keep pooled score/F1 unchanged and label the two AP definitions explicitly.
