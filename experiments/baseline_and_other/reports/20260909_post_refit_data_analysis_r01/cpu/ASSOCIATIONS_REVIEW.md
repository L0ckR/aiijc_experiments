# Corrected geometry association review (r02)

`geometry_stack7_associations_r02.json` is a descriptive analysis of nested-r02 stack7 held-out OOF predictions. It reports raw Spearman correlations and size-only partial rank correlations that residualize both the feature rank and the event rank against `log_faces`, `log_vertices`, and `log1p(surface_area)`. It does not select model features or establish causes.

There was no separate pinned pre-run config or command file for r02. The method was specified in root steering; the post-run reproduction command is recorded in `EXECUTION_HISTORY.json` and must not be treated as preregistration.

`tri_regular_q75` is the 75th percentile of `2*sqrt(3)*|cross(e1,e2)| / sum(edge_length^2)`: a dimensionless equilateralness index in `[0, 1]`, where a larger value indicates more regular triangles. Vertices are shifted to the bounding-box minimum and scaled by the maximum bounding-box span. For meshes with more than 50,000 valid faces, triangle-local distributions use deterministic seed-42 uniform face subsampling to 50,000 faces, rather than area weighting.

`render_components_max` is the maximum across six 128×128 contact-sheet views of `log1p(number of foreground connected components)`. Foreground uses `(1 - min(RGB)) > .04`; a larger value is a more fragmented projected mask under that fixed heuristic.

| Descriptive association | Partial rank | Raw fold correlations | Missing fraction |
| --- | ---: | --- | ---: |
| noisy vs `tri_regular_q75` | +0.5018 | +0.6327, +0.6167, +0.6168 | 0 |
| quality true vs `render_components_max` | −0.2119 | −0.2770, −0.2973, −0.2852 | 0 |
| simple vs `ratio_surface_area_bbox_volume` | +0.3937 | +0.4552, +0.4322, +0.4141 | 0.4181 |
| simple vs `pca_2` | −0.3740 | −0.4193, −0.4402, −0.4277 | 0 |
| lowpoly vs `render_normal2_entropy_mean` | +0.2164 | +0.1516, +0.1469, +0.1501 | 0 |
| lowpoly vs `tri_normal1_entropy` | +0.2027 | +0.1473, +0.1241, +0.1170 | 0.0045 |

The corpus and OOF predictions were already used in development. Missingness, mesh tessellation, rendering, label co-occurrence, and unmeasured geometry can confound every association.
