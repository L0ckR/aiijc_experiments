# Logistic stacking experiment

Fixed setup: logistic regression, C=0.1, seed 42, three existing folds.
Inputs are clipped logits from the base, runA, geometry and runB OOF files.
Two representations were tested: four predictions for the target alone,
and all 44 predictions including other labels. Meta-models are fitted on
two folds and predict the remaining fold. Quality calibration and F1
thresholds are evaluated both on all resulting OOF rows and by held-out
calibration folds.

| Method | All-OOF calibrated score | Held-out calibration score |
| --- | ---: | ---: |
| Current per-class weighted ensemble | 14.535635 | 14.385779 |
| Same-label logistic regression | 14.454371 | 14.252436 |
| Cross-label logistic regression | 14.329567 | 14.054867 |

Decision: retain the existing per-class weighted ensemble. No new
submission was generated from the inferior stackers. Raw results and
probabilities are persisted under `models_stacking/`; summary metrics are
in `reports/stacking_experiment.json`.

Reproduction: `.venv/bin/python scripts/experiment_stacking.py` from the
project root. This command completed successfully.

Limitations: base learners were not retrained inside outer meta-model
splits; older ensemble weights were selected using all original OOF rows.
These diagnostics are not fully nested CV or verified leaderboard scores.
Checkpoint selection also uses each model's validation fold, so model
selection optimism remains. A leaderboard score cannot be inferred from
these measurements.
