# Fully nested defect experts to quality

Three outer folds were evaluated. In each fold, feature experts were fit only on the outer-fit partition; quality logistic regression used only calibration expert probabilities; its threshold was selected on calibration and evaluated on the held outer fold. This is a diagnostic experiment and produces no submission.

Per-fold results and predictions are in `results.json` and `predictions.npz`. The experiment is not promoted until compared with direct quality and the deterministic zero-defect rule under the same outer splits.
