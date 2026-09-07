# Statistical feature campaign: measured results

## Scope and data audit

Generated 687 new numeric mesh/render descriptors and 22 within-object ratios;
807 total candidates including the existing geometry and welded topology.
Feature extraction succeeded for all 8964 train and 669 test objects.
Exact mesh/image file duplicates, train/test exact hash overlap, and label
quality/defect contradictions: zero. Exact hashes do not rule out near duplicates.
Diagnostic held-out train/test-classifier AUC: 0.471262 (no clear separability
detected by this check; not proof of identical distributions).

3717 training meshes exceed the old 120000-face sampling threshold. Whole-mesh
topology and total-area/volume descriptors calculated from those sampled faces
are masked as missing in the new pipeline. Constant/duplicate columns are
identified using fitting rows only; infinities become missing, not zeros.
Source meshes and labels are unchanged. Isolation Forest and IQR diagnostics
produce a 100-object review queue; no outlier is automatically deleted.

## Minimal contribution tests

Fixed 300-tree depth-5 MultiLogloss learner, trained on fold 2; evaluated on
fold 1 with threshold/quality calibration on the other half of that fold.
Each row adds its block to the currently accepted set, not to all earlier rows.

| Block | Score | Delta from accepted set | Decision |
| --- | ---: | ---: | --- |
| Original features | 11.451933 | — | Reference |
| Cleaning + welded topology | 11.483001 | +0.031068 | Screening baseline; change not stable across halves |
| Triangle statistics | 11.659641 | +0.176641 | Keep: both halves improve |
| Multiscale local covariance | 11.676139 | +0.016498 | Reject: below 0.03 and one half worsens |
| Six-view render statistics | 12.489821 | +0.830179 | Keep: both halves improve |
| Ratios | 12.525269 | +0.035449 | Reject: one half worsens |

429 raw selected columns; 408 remain after train-fitted cleaning in the
screening and fold-0 fits. The saved schema is authoritative for each model.

Control on original fold 0 (not used to select new blocks):
11.458156 -> 12.444003, delta **+0.985848**.
200 paired object-bootstrap resamples, seed 2026: percentile 95% interval
**[+0.631552, +1.277483]**. Conditional on the fitted models, not a bound on all
training/selection uncertainty. Fold 0 was used in historical experiments,
so this is a new-round control, not a never-used dataset.

## Stronger per-label CatBoost

11 independent binary classifiers, depth 6, 800 trees, learning rate 0.05,
SqrtBalanced class weights; settings fixed before control results. Seed 42,
43, 44 for the three original folds. No early stopping on outer validation.

- All-OOF calibrated score: **12.827511915**.
- Cross-fold calibration score: **12.683680507**.
- Cross-calibrated quality F1: 0.624072281.
- Cross-calibrated weighted defect F1: 0.644295769.
- Previous best standalone CatBoost all-OOF calibrated score: 11.925780958.

These OOF estimates follow feature selection; they are not fully nested
validation. The 15.64576 target is not reached.

## Contribution to the existing neural ensemble

Replacing the old geometry source with the new one, keeping existing neural
weights, gives 14.541131 vs 14.535635 with all-OOF calibration, but **14.421791
vs 14.433264** with held-out calibration. Half replacement scores 14.386238
under held-out calibration. No promotion of the existing selected ensemble.
The standalone improvement does not establish an ensemble improvement.

## Files and reproduction

- Research and sources: `reports/stat_features_research.md`.
- Extraction: `scripts/build_stat_features.py` and `src/stat_features.py`.
- Training/ablation/full-refit: `scripts/experiment_stat_features.py`.
- Logs: `reports/stat_features_experiment.log`.
- Raw measured reports, feature importances, cleaning schemas and review queue:
  `models_stat_v1/`.
- Final refit completion must be confirmed by `models_stat_v1/full_train/manifest.json`.
- Inference: `python scripts/predict_stat_features.py`.

The full-refit stage trains each classifier on all 8964 objects with seed 42,
using frozen OOF calibration. Its test submission is separate from the existing
neural ensemble; no test-label metric can be measured locally.

## Completion verification

All 11 final classifiers completed training on 8964 objects. The manifest
records seed 42 and 800 iterations. `scripts/predict_stat_features.py` reloaded
the saved models and reproduced `full_train/submission.csv` byte-for-byte.
Submission validator passed: 669 unique test IDs, exact required columns
including `abstract`, no missing values, binary labels only.
SHA256: `33fd5d4e1bd73b37c56ff4e6fb5f1e31757544f4acfea176ca95c846b2272ebc`.
All 32 unit tests passed. This new campaign was executed locally on CPU, not
independently rerun in Colab; prior Colab verification concerns the old ensemble.
