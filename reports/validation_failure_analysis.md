# Observed validation mistakes

`scripts/build_failure_gallery.py` builds a deterministic four-case gallery
from the current four-source OOF ensemble. Thresholds are trained on the
other two original folds. Cases are selected by largest error margin within
quality false-positive/false-negative and defect false-positive/false-negative
categories. This intentionally extreme selection is not representative.
Checkpoint and ensemble selection used OOF labels, so the analysis is not
an independent generalization estimate.

The gallery was rendered and visually inspected. Organizer labels were
checked against the original train.csv:

- cb766654-3549-428c-8956-84ae895f6462: smooth boat-like object, simple=1.
  Smoothness does not imply good quality under the competition definition.
- 99d8d0dc-bced-414c-a870-fc3621e72e2c: tubular shape with uneven-looking
  surface and visible opening, quality=1 and all defects=0. A visible opening
  alone does not establish a non-volumetric mesh.
- bcc75f8a-add0-4bd1-ba73-8c572a771305: small spatially separated scene elements,
  set=1 but scale=0. Frame occupancy is not identical to semantic scale quality.
- 2296b280-b40e-4189-bca3-4e672323583d: helical object, disk-like end views;
  intersection=1, lowpoly=1, partial=1, scale=1. Side-view visibility may not
  capture occlusion from other directions.

These visual observations generate hypotheses, not causal explanations or
proof of annotation errors. No labels were modified. Test examples remain
explicitly unlabeled and are not called confirmed failures.

The notebook now includes the CSV/PNG gallery and assertions against the
organizer labels. These small artifacts are included by the packager so
the demonstration can run with test-only raw data. Regeneration requires
the complete train renders and original model OOF tables.

Verification: the final edited notebook executed top-to-bottom successfully
with nbconvert, including the gallery assertions, existing Grad-CAM/SHAP
cells and submission validation. Output: `notebooks/visualization_executed.ipynb`.
All 16 unit tests passed, including two tests that ensure selected gallery
cases are genuine label disagreements and that perfect predictions do not
produce invented failures. This is local execution, not a new Colab run.
