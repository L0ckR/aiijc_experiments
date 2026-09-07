# Surface-boundary train associations

Fixed manifest train subset: 1,553 rows only. These are descriptive univariate associations; they are not causal CFD evidence, model selection, or held-screen validation. AP is shown for both increasing and decreasing directions, so a relation where fewer boundaries corresponds to good quality is visible.

## OUTPUT:open (support 93)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| welded_largest_loop_span_bboxnorm | 0.119/0.057 | 0.541 | 0.549 |
| raw_largest_loop_span_bboxnorm | 0.114/0.059 | 0.525 | 0.390 |
| welded_boundary_length_fraction | 0.114/0.058 | 0.528 | 0.516 |
| raw_max_loop_length_fraction | 0.108/0.057 | 0.553 | 0.390 |
| raw_largest_loop_diameter_or_span_bboxnorm | 0.101/0.059 | 0.524 | 0.390 |

## OUTPUT:partial (support 64)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| welded_boundary_max_edge | 0.133/0.026 | 0.748 | 0.516 |
| raw_boundary_max_edge | 0.130/0.026 | 0.757 | 0.378 |
| raw_largest_loop_diameter_or_span_bboxnorm | 0.114/0.027 | 0.731 | 0.390 |
| raw_largest_loop_span_bboxnorm | 0.110/0.027 | 0.726 | 0.390 |
| welded_largest_loop_span_bboxnorm | 0.092/0.027 | 0.709 | 0.549 |

## OUTPUT:artifacts (support 74)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| welded_max_boundary_component_length_bboxnorm | 0.114/0.036 | 0.643 | 0.516 |
| raw_max_boundary_component_length_bboxnorm | 0.099/0.032 | 0.699 | 0.378 |
| raw_boundary_branches | 0.090/0.034 | 0.664 | 0.607 |
| welded_boundary_edges | 0.085/0.037 | 0.626 | 0.513 |
| raw_boundary_length | 0.084/0.034 | 0.654 | 0.378 |

## OUTPUT:intersection (support 18)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| welded_max_boundary_component_length_bboxnorm | 0.050/0.010 | 0.584 | 0.516 |
| raw_max_boundary_component_length_bboxnorm | 0.035/0.012 | 0.524 | 0.378 |
| raw_orientation_conflict_fraction | 0.035/0.009 | 0.659 | 0.862 |
| welded_area_tiny_components | 0.034/0.009 | 0.659 | 0.404 |
| welded_area_components | 0.034/0.009 | 0.642 | 0.000 |

## OUTPUT:noisy (support 436)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| raw_max_boundary_component_length_bboxnorm | 0.587/0.182 | 0.781 | 0.378 |
| raw_boundary_branches | 0.534/0.200 | 0.719 | 0.607 |
| raw_boundary_edges | 0.518/0.187 | 0.748 | 0.376 |
| raw_boundary_branch_vertices | 0.513/0.201 | 0.714 | 0.607 |
| raw_boundary_components | 0.496/0.189 | 0.740 | 0.376 |

## OUTPUT:quality (support 234)

| feature | AP(increasing/decreasing) | AUC | zero fraction |
|---|---:|---:|---:|
| raw_area_largest_component_fraction | 0.262/0.114 | 0.683 | 0.000 |
| raw_area_components | 0.114/0.256 | 0.320 | 0.000 |
| raw_boundary_length_fraction | 0.121/0.234 | 0.326 | 0.378 |
| raw_max_boundary_component_length_bboxnorm | 0.129/0.233 | 0.329 | 0.378 |
| raw_boundary_edges | 0.125/0.233 | 0.334 | 0.376 |

Raw and welded blocks measure the same topology before/after exact coordinate welding; divergence therefore flags duplicate-coordinate indexing sensitivity. Several count/fraction columns are controls already partly covered by g766. The additional loop length, span, diameter and area-weighted shell summaries describe surface boundaries, not volume-cell CFD quantities such as non-orthogonality or Jacobians.
