# Face-cap coverage

`log_faces` was converted with `round(expm1(log_faces))`; labels were validated numeric binary before int8. This is descriptive class mix and OOF-error coverage, not causal evidence or a score estimate.

| cap | objects | all train |
|---|---:|---:|
| >50k faces | 4,889 | 54.54% |
| >120k faces | 3,715 | 41.44% |

At >50k, cap coverage is 86.74% for noisy positives vs 41.75% noisy negatives, but 30.26% for lowpoly positives vs 57.96% negatives. At >120k these are 71.64%/29.45% for noisy and 17.71%/44.79% for lowpoly. Quality FP/FN coverage is 60.81%/55.99% at >50k and 47.97%/43.11% at >120k. OOF errors come from frozen nested-r02 stack7 predictions, aligned by item ID.

The face cap affects legacy triangle-local sampling; coverage differences can be confounded by object family, tessellation, labels, and prediction error mechanisms.

Verification r02: derived `log_faces > log1p(50000)` matches cached `tri_sampled == 1` exactly for all 8,964 rows (0 mismatches; 4,889 each), with unique aligned labels/features/stat/prediction IDs and prediction shape 8964×11. The `>120k` partition is only a raw-face-count proxy; it is not a separate legacy cap flag.
