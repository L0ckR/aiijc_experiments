# Versioned quality AP diagnostics

The frozen evaluators and completed reports remain unchanged. `evaluate_nested_seven_stack_r03.py` preserves r02 fitting, calibration, binary prediction, competition-score, and bootstrap code, while saving both the direct quality head score and the actual per-outer-recipe reconciled quality score. Quality diagnostics now expose `direct_quality_ap` and `reconciled_quality_ap`; defect AP is unchanged.

`diagnose_nested_seven_quality_ap.py` is an additive posthoc verifier for a completed r02 evaluation. It reads saved held quality/defect tensors and saved recipes, reproduces every binary decision exactly, verifies the official pooled metrics are unchanged, and writes matched direct/reconciled scores without fitting or changing thresholds.

`diagnose_production_new_signals_quality_ap.py` writes an addendum beside an immutable production blend report. It reuses every saved fold recipe, verifies quality binaries for quality-changing arms, and never rewrites original results.

Tests cover nonzero alpha under both product and max rules and ensure different held folds use their own recipes.
