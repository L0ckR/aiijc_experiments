# Threshold stability experiment

Motivation: the actual T4 replay differed by one intersection prediction,
whose probability lay very close to the fitted threshold. This experiment
tests regularization using only training OOF labels, not that test object.

The same ensemble weights and quality rule/alpha are held fixed. Thresholds
are calibrated on two original folds and evaluated on the third. Pooled
scores from `scripts/audit_threshold_stability.py`:

| Method | Score |
| --- | --- |
| Exact breakpoints (existing) | 14.463664 |
| Grid step .01 | 14.445414 |
| Grid step .02 | 14.428019 |
| Grid step .05 | 14.430710 |
| Grid .01, average F1 over +/- .02 | 14.438664 |
| Grid .01, average F1 over +/- .05 | 14.428500 |

All tested variants underperformed the existing method. None was promoted;
submission weights and thresholds were not changed. Detailed per-fold
metrics and thresholds are in `reports/threshold_stability.json`.
This is a threshold-calibration diagnostic, not fully independent validation:
original model and ensemble selection used OOF labels.

Separate read-only sensitivity audit of the current 669-object test
probability table: 1 binary decision lies within 1e-5 of its threshold,
2 within 1e-4, and 7 within 1e-3 (out of 7,359 decisions). The closest one
is intersection, consistent with the observed T4 difference. These counts
measure potential sensitivity, not actual errors or guaranteed changes.
Test margins were inspected only after the OOF comparison; they were not
used to fit or choose any threshold.

All 18 unit tests passed. Exact cross-hardware CSV equality remains
unestablished; this negative experiment does not resolve that requirement.
