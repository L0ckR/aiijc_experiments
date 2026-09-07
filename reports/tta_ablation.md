# runB reflection TTA ablation, fold 0

Paired inference on the same saved checkpoint and 3003 validation objects.
The existing normal-map-aware reflection TTA was compared with no TTA.

| Calibration | TTA score | No TTA score |
| --- | ---: | ---: |
| Fitted on evaluated fold | 14.219638 | 14.224991 |
| Fixed from other folds' TTA predictions | 13.882535 | 13.837610 |

Decision: retain TTA. The tiny increase under same-fold calibration does
not justify replacing the established inference procedure. Other-fold
calibration favors TTA, though it is itself fitted to TTA probabilities.
Neither result is an independent final generalization estimate: this
checkpoint was selected on the evaluated fold.

Completed command: `.venv/bin/python scripts/evaluate_tta.py`.
Detailed metrics and raw no-TTA probabilities are stored in
`models_runB/tta_ablation_fold_0.json` and
`models_runB/oof_no_tta_fold_0.csv`. No submitted probabilities were changed.
