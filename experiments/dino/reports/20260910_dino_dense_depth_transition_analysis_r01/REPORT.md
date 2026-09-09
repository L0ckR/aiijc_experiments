# Fixed DINO depth transition diagnostic

This is a posthoc description of already frozen screen predictions. It performs no fitting, recalibration, or threshold selection; the 1021-row screen is reused development data.

## Seed 42

Depth12 minus depth4 score: **-0.103861** = quality -0.262549 + defects +0.158689.
Quality transitions: 26 wrong→right and 22 right→wrong; specifically FP→TN 24, TN→FP 4, FN→TP 2, TP→FN 18.
The 4 new quality false positives all have a true defect. 0 of those rows also repairs at least one true defect (0 cells).

## Seed 43

Depth12 minus depth4 score: **-0.195151** = quality -0.336571 + defects +0.141420.
Quality transitions: 29 wrong→right and 25 right→wrong; specifically FP→TN 26, TN→FP 3, FN→TP 3, TP→FN 22.
The 3 new quality false positives all have a true defect. 1 of those rows also repairs at least one true defect (1 cells).

The defect block improves in aggregate for both seeds, while quality loses more points. Newly introduced quality false positives are too few to explain the quality loss: most adverse quality transitions are TP→FN. The overlap counts are associations between frozen decisions and do not identify a causal mechanism or justify a new decision rule.
