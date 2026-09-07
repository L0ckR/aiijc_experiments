# Four-source ensemble, 2026-09-05

The completed ConvNeXt-base runB has 8964 OOF rows, three checkpoints,
and exactly the same fold assignments as the base and runA models.

Measured OOF scores after threshold and quality calibration:

| runB share in previous ensemble | Score |
| --- | --- |
| 0.25 | 14.470441 |
| 0.50 | 14.494075 |
| 0.75 | 14.452731 |
| 1.00 | 14.249981 |

Selected share: 0.50. The other half uses the persisted per-class weights
from `models/ensemble_image_geometry_search.json`. Quality F1 is
0.7405149051 and weighted defect F1 is 0.7088926408.
These are selection-set OOF measurements, not independent estimates or
verified leaderboard scores. The target 15.64576 is not established.

Verified commands, from the project root:

```bash
.venv/bin/python scripts/calibrate_runB_blend.py
.venv/bin/python scripts/predict_runB_blend.py
.venv/bin/python scripts/validate_submission.py submission_runB_blend_platform.csv --data data/AIC_data
.venv/bin/python -m unittest discover -s tests -v
```

The submission has 669 unique test IDs and binary predictions in plain
platform columns, including `abstract`. Its adjacent manifest records
SHA-256 hashes for the probabilities, ensemble recipe and submission.
The previous `submissions_fine_platform.csv` remains available for comparison.

Base and runA test inference were rerun to save raw image probabilities;
base inference also saved raw CatBoost probabilities. The completed runB
inference used the prior exporter, so the blending script reverses its
known quality calibration (alpha=0.65, max rule). This is recorded in the
manifest. Future inference saves raw image probabilities directly, which
the blending script prefers when present.

All four existing tests pass. Full Colab execution, final presentation
alignment and a platform score for this candidate remain to be verified.

## Per-class follow-up

`scripts/audit_runB_blend.py` selects calibration on two folds and evaluates
the third. Pooled scores: previous ensemble 14.288106, fixed half runB
14.325654, per-class runB shares 14.385779. This is not fully nested model
validation: the previously selected ensemble weights already used all OOF
labels. Detailed fold results are in `runB_calibration_audit.json`, and
class F1 measurements are in `runB_per_class_audit.csv`.

Coarse runB shares {0, .25, .5, .75, 1} selected per defect on all OOF rows
give a selection score of 14.535635. Quality keeps a 50% runB share before
quality calibration. The final quality alpha is .70, with the max rule.

Verified candidate generation:

```bash
.venv/bin/python scripts/calibrate_runB_blend.py --per-class
.venv/bin/python scripts/predict_runB_blend.py --config models/ensemble_runB_per_class.json --out submission_runB_per_class_platform.csv
.venv/bin/python scripts/validate_submission.py submission_runB_per_class_platform.csv --data data/AIC_data
```

The candidate passes the 669-object platform schema check. It remains a
separate candidate; neither its leaderboard score nor superiority on the
test labels has been established.

## Checkpoint inference verification

On 2026-09-05, runB inference was rerun from all three saved checkpoints
using `scripts/predict.py --image-only`, saving raw image probabilities.
The per-class candidate was then rebuilt with those raw values, without
inverting quality calibration. Its SHA-256 before and after was identical:

`d04cd074e40750d80f3898ee56dd14d4d408e88f80ae150645d14c74eb4be8b9`

Base and runA raw probabilities and CatBoost probabilities had likewise
been regenerated from checkpoints in the preceding verification. This
establishes local checkpoint-to-CSV reproduction for the current candidate;
it does not establish clean Colab reproduction or a leaderboard score.

The presentation was rebuilt to 13 pages with current measured metrics,
calibration caveats, failed stacking experiments, and executed notebook
visualizations. Visual inspection exposed and fixed a pre-existing canvas
autoscaling error which placed text outside slide bounds. The rebuilt
results, calibration and reproducibility slides were rendered and reviewed.
