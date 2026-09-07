# Posthoc quality-score diagnostics

Explanatory replay only: no training, fitting, threshold changes, or model selection. AP is measured on continuous fold0 quality scores.

| Seed | Baseline raw | Baseline reconciled | PAQA raw alone | 90/10 raw | 90/10 reconciled |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.708240540 | 0.716312085 | 0.383350240 | 0.697814521 | 0.706171810 |
| 43 | 0.713065325 | 0.716061317 | 0.383350240 | 0.701596530 | 0.707880428 |

The candidate raw quality AP is lower in both seeds. Reconciliation improves candidate AP relative to its own raw score, but does not exceed the correspondingly reconciled baseline. Positive thresholded F1 deltas therefore come from the frozen calibration boundary, not improved overall ranking.

Original fold0 is reused development data; this diagnostic adds no independent evidence.
