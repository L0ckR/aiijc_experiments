# Label-free posthoc edge scalar distributions

Source edge_scalar.npy is reshaped[N,6cameras,3channels,4statistics(mean,std,p95,positive_fraction)]. No scalers fitted, no labels/test data/metrics read. Exact fixedmanifest ID order and upstream hashes verified.

| Channel | Objects with any visible signal | Nonzero views /18444 | Median occupancy |95th percentile occupancy |
|---|---:|---:|---:|---:|
| dihedral_over_pi | 3054 | 18209 | 0.062141 | 0.331804 |
| boundary | 1542 | 7348 | 0.000000 | 0.007573 |
| nonmanifold | 835 | 3087 | 0.000000 | 0.001355 |

All3074 objects have at least one visible signal across all channels/views. No constant scalar columns. All finite. Boundary/nonmanifold signals are mostly absent per view and have small support when present. This can attenuate global-pooled image effects; it does not demonstrate missing classifier information or a score benefit.

Camera means/medians/nonzero counts and percolumnmin/max/mean/std/zerofraction are in results.json. These are visibility/mask statistics, not defect frequencies.
