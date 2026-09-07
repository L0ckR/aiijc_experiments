Control correction: this r01 baseline mixedstatintoquality and is not the LB-best recipe. Use [r02](../20260907_strong_complementarity_r02/README.md) for the authoritative paired comparison. Historical measurements below are retained.

# Strong complementary-family screen

This run compares the fixed current SigLIP/DINO/stat baseline (`.45/.45/.10`)
with a same-label logistic blend of that family plus the historical ConvNeXt
base, runA, geometry and runB OOF predictors. Every source covered the same
8,964 label IDs. For each outer held partition, fitting, calibration and held
rows are disjoint; quality reconciliation and all thresholds use calibration
rows only.

The predeclared C=.1 logistic candidate improved the common pooled score on
both split seeds: **14.479187** versus **14.317883** (+.161304, conditional
paired bootstrap95 [.042328, .284244]) for seed42, and **14.476178** versus
**14.335542** (+.140636, [.037314, .242384]) for seed43. The mean candidate
score is 14.477683, +.150970 over the mean baseline 14.326712. Quality F1 and
weighted defect F1 each rose in both pooled evaluations.

This is descriptive cross-calibration only. The existing component OOF files
have heterogeneous training/checkpoint-selection histories, so these figures
are neither nested independent validation nor an LB claim. A test candidate
requires a separate audit of all seven test probability files, then a full
OOF refit and calibration protocol.
