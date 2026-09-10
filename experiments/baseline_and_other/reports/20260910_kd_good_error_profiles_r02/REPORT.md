# KD quality-good error profiles

This is a descriptive analysis of the completed original nested Stack7 KD and hard-label predictions on their pooled 8,964 outer-held rows. It does not fit a model, alter thresholds, or establish a causal effect of visual support.

## Good quality cohorts and matching outer-development support

Each held object uses cosine search over its own outer development split only: frozen mean of six SigLIP views, L2-normalized, `k=10`. The table gives pooled medians with [q25, q75].

| seed | cohort | rows | top-10 good-neighbor fraction | nearest cosine |
|---:|---|---:|---:|---:|
| 42 | rescued | 130 | 0.300 [0.200, 0.500] | 0.927 [0.916, 0.940] |
| 42 | lost | 28 | 0.200 [0.100, 0.400] | 0.927 [0.918, 0.946] |
| 42 | persistent_fn | 279 | 0.200 [0.100, 0.300] | 0.931 [0.916, 0.945] |
| 42 | retained_tp | 935 | 0.500 [0.300, 0.700] | 0.930 [0.912, 0.944] |
| 43 | rescued | 124 | 0.350 [0.200, 0.500] | 0.930 [0.915, 0.942] |
| 43 | lost | 46 | 0.250 [0.100, 0.400] | 0.922 [0.906, 0.942] |
| 43 | persistent_fn | 302 | 0.200 [0.100, 0.300] | 0.930 [0.916, 0.944] |
| 43 | retained_tp | 900 | 0.500 [0.300, 0.700] | 0.930 [0.913, 0.944] |

KD rescues have lower median top-10 good-neighbor fractions (0.30 / 0.35 for seeds 42/43) than retained true-good objects (0.50 / 0.50), while nearest-cosine medians are similar (about 0.927–0.932). Persistent false negatives also have lower support (0.20 / 0.20). This is an association in the frozen descriptor, not evidence that neighbor scarcity caused any prediction change.

## Quality false positives by true defect burden

| seed | model | singleton FP / rows (rate) | multi-defect FP / rows (rate) | all FP |
|---:|---|---:|---:|---:|
| 42 | hard | 463 / 6372 (7.27%) | 107 / 1220 (8.77%) | 570 |
| 42 | stack7_kd | 479 / 6372 (7.52%) | 112 / 1220 (9.18%) | 591 |
| 43 | hard | 402 / 6372 (6.31%) | 93 / 1220 (7.62%) | 495 |
| 43 | stack7_kd | 421 / 6372 (6.61%) | 104 / 1220 (8.52%) | 525 |

KD adds 21 false-good objects for seed 42 (570→591) and 30 for seed 43 (495→525), in both singleton and multi-defect strata. Exact true-defect-profile counts are retained in `output/quality_fp_exact_profiles.csv`; no profile was selected as a new training target.

## Scope

- Completed in 3.376 seconds on CPU; all 8,964 pooled IDs and three outer partitions were checked.
- Development data are reused. The findings guide investigation only and do not support a threshold change, seed choice, or single-model promotion.
- Neighbor reference labels exclude the matching outer calibration and held rows, but visual similarity is not a semantic label or an identity proof.
