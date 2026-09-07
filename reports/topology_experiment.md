# Exact welded topology experiment (in progress)

The original feature extractor samples faces above 120,000 before computing
edge incidence and connected components. In the training cache, 3717 of
8964 meshes exceed this limit. Coincident vertices are also left separate
for edge/component calculations. These operations can create apparent
boundaries or disconnected parts that do not describe the original surface.

New features use all faces up to 2,000,000 and merge vertices on a grid of
1e-7 times the maximum bounding-box extent. Larger, invalid or empty meshes
receive an explicit availability=0 flag, without claiming exact topology.
The quantization tolerance is an approximation; nearby distinct surfaces
may merge and points near grid boundaries may remain separate.

Initial sequential-cache snapshot: 1068 objects processed, 1046 with exact
welded topology available. Of those, 423 had original boundary-edge ratio
above .3 but welded ratio below .01. Median connected components changed
from 125.5 to 9. This is a partial-data diagnostic, not a random sample or
evidence of improved classification. Full feature extraction is still live.

The new extractor preserves the existing caches. Per-object JSON files
support resumption. Unit tests cover a closed tetrahedron stored as
triangle soup, an open triangle and the explicit face-count limit. All
six project tests pass.

`scripts/train_geometry.py` now accepts additional feature tables, records
fold assignments and training parameters, and limits CPU threads. The
standalone `scripts/predict_geometry.py` supports matching extra test
features. On the existing base CatBoost models it reproduced the 669-row
raw probability CSV byte-for-byte.

Next gate: finish train/test topology features, train into a separate model
directory, and compare OOF performance and ensemble contribution on the
same folds. Current submission and model weights are unchanged.

## Completed first model

Train/test topology extraction completed. CatBoost with the new features
and the original F1 early-stopping metric trained in `models_topology/`.
Standalone calibrated OOF score: 11.788888 (old geometry: 11.626484).

Replacing the old geometry probabilities within the fixed current image
ensemble gave:

| Replacement | All-OOF calibrated | Held-out calibration |
| --- | ---: | ---: |
| 0% | 14.535635 | 14.433264 |
| 50% | 14.525381 | 14.371999 |
| 100% | 14.532718 | 14.426619 |

Decision: retain the current submission. Better standalone geometry did
not improve this fixed mixture. Full details are stored in
`models_topology/ensemble_comparison.json`. As elsewhere, this calibration
diagnostic is not fully nested model validation.

## Topology with Logloss early stopping

`models_topology_logloss/` completed the same three folds with extra topology
and Logloss early stopping. Standalone OOF: 11.925781. Replacing the geometry
source fully improved the fixed mixture slightly:

| Source | All-OOF calibrated | Held-out calibration |
| --- | ---: | ---: |
| Original geometry | 14.535635 | 14.433264 |
| Topology + Logloss | 14.549003 | 14.451140 |

This is a small exploratory gain, not established leaderboard superiority.
The separate `models/ensemble_topology_logloss.json` config records test
probability source paths as well as weights and thresholds. The candidate
`submission_topology_logloss_platform.csv` is generated from those sources.
The ongoing Colab verification still targets the previous candidate so its
reference remains stable throughout that experiment.

### Per-class caution

The topology/Logloss candidate predicts 67 test intersections, versus 9
in the prior candidate. On OOF, intersection F1 falls from .112224 to
.098392 and predicted positives rise from 392 to 950 (107 true positives
in the labels). Quality F1 improves from .742013 to .744297, accounting
for the small aggregate gain; weighted defect F1 actually falls from
.711550 to .710603. Do not interpret the aggregate improvement as better
performance on every defect. The candidate remains experimental pending
platform evaluation.
