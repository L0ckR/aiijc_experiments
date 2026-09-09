# Quality/defect consistency addendum

This is a frozen-binary diagnostic, with no fit or model selection.

- TP: 1038 rows; predicted any defect 158, predicted no defect 880.
- TN: 7125 rows; predicted any defect 7022, predicted no defect 103.
- FP: 467 rows; predicted any defect 168, predicted no defect 299.
- FN: 334 rows; predicted any defect 291, predicted no defect 43.

Among 363 singleton-defect quality false positives, the corresponding true defect was already predicted positive in 95 and missed in 268. This separates internally inconsistent quality decisions from shared defect-recognition failures.

The historical hard-OR contrast changes 472 quality decisions and has score delta -0.371208. It is posthoc, previously tested, and is not a new candidate or promotion result.
