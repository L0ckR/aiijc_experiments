# Statistical geometry feature campaign

## Sources consulted

1. Zhang et al., *No-Reference Quality Assessment for 3D Colored Point Cloud
   and Mesh Models*: https://arxiv.org/abs/2107.02041 . Geometry-domain natural
   scene statistics and entropy motivate distribution descriptors here. Their
   subjective quality-regression benchmarks are not this multi-label challenge;
   this implementation is an adaptation, not a reproduction of their method.
2. *Machine Learning-Based Supervised Classification of Point Clouds Using
   Multiscale Geometric Features*:
   https://www.mdpi.com/2220-9964/10/3/187 . Motivates local covariance
   eigenfeatures over multiple neighborhoods. Here k=8,24,64 on an area-uniform
   surface sample, not arbitrary original vertex sampling.
3. McDonald and Deotte, winning Kaggle solution overview:
   https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/ .
   Transferable ideas: domain-derived aggregates, explicit validation, feature
   selection. Fraud-specific entity IDs and time features are not transferable
   to meshes and are not used.

## Implemented hypotheses (not claims of improvement)

- Triangle aspect/regularity/area-tail statistics and normal distributions:
  degenerate, lowpoly, noisy and axis-aligned geometry.
- Multiscale surface covariance eigenfeatures: variation, planarity, linearity,
  sphericity, entropy and local roughness; robust moments and quantiles.
- Six-view silhouette components, holes, occupancy, compactness and borders;
  interior normal-map gradients at three offsets and normal channel entropy.
- Within-object ratios: normalized variation, tail ratios and shape/volume
  relations. No label encoding or features derived from test membership.

## Data cleaning

Original feature extraction subsamples faces above 120000 before topology
computation. Boundary/connectivity and total area/volume from that subset are
not whole-mesh quantities. In the new pipeline they are masked as missing for
affected objects; the exact bounded welded-topology cache is separate.
Original meshes, labels, historical features and checkpoints are unchanged.

Infinity becomes missing, not an arbitrary zero. Constant and exact-duplicate
columns are removed using only the current fitting rows. CatBoost handles
missing numerical values. Invalid faces/nonfinite vertices produce flags and
are excluded only inside temporary descriptor computations. Exact file hashes
identify some duplicate candidates; no automatic label repair or row deletion.
Train/test KS statistics and a held-out adversarial classifier diagnose shift;
neither diagnostic chooses features or alters labels.
`scripts/audit_stat_outliers.py` also builds a train-only Isolation Forest/IQR
review queue. Zero-IQR rare/binary columns are counted separately, not divided
by an arbitrarily tiny denominator. Review candidates are not automatic errors.

## Prespecified experiment

Screen on original fold 1 using models trained on fold 2, with thresholds and
quality blend fitted on the other half of fold 1. Add blocks in fixed order
triangles, local geometry, renders, ratios, requiring score delta >0.03 and
positive deltas in both halves. Fold 0 confirms baseline versus selected blocks
using calibration from fold 1; it does not select feature blocks.
This is a new-round control, not a pristine never-used historical holdout.

Screening uses 300 depth-5 MultiLogloss trees. Final learning uses independent
800-tree depth-6 classifiers for each label, SqrtBalanced weights, 3-fold OOF
and then a real refit on all 8964 objects. The stronger final-model settings are
fixed in advance, not tuned on the control fold. OOF after feature selection is
not nested validation; it must be reported with that limitation.

Commands:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/build_stat_features.py --workers 6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/experiment_stat_features.py
```

Results are written incrementally to `models_stat_v1/`. Do not infer completion
from the existence of this design document: `full_train/manifest.json` and the
final console `DONE` are completion artifacts.
