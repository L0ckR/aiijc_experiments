# CatBoost Logloss early-stopping control

Completed training: 3 folds × 11 labels, same original features and seed 42,
1200 maximum iterations, CPU with two threads. Only early-stopping metric
changed from F1 to Logloss. Fold assignments were verified identical to
the current ensemble. Checkpoints, configuration, OOF probabilities and
calibration are saved under `models_geometry_logloss/`.

Standalone calibrated OOF score improved from 11.626484 to 11.760176.
This improvement did not carry into the current image ensemble:

| Replacement of old geometry source | All-OOF calibrated | Held-out calibration |
| --- | ---: | ---: |
| 0% (current) | 14.535635 | 14.433264 |
| 50% | 14.516089 | 14.401850 |
| 100% | 14.516407 | 14.404490 |

The image and per-class mixture weights were held fixed. This diagnostic
uses different calibration choices from the earlier per-class weight
selection audit; compare methods within this table, not across audits.
It is not fully nested model validation because old weights used all OOF.

Decision: do not replace the current geometry source. No new submission
was produced. Test the welded-topology features separately after extraction.

Completed commands:

```bash
.venv/bin/python -u scripts/train_geometry.py --data data/AIC_data --output models_geometry_logloss --eval-metric Logloss --threads 2
.venv/bin/python scripts/evaluate_geometry_candidate.py --models models_geometry_logloss
```
