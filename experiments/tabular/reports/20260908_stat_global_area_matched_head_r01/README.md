# Global-area local covariance matched head

Three equal-width CatBoost arms used the same 330 legacy numeric nonlocal/render columns and 357 local slots. The global arm applied v2 values only on the predeclared 1,646 `tri_sampled>0` meshes; it copied legacy local values on the remaining 1,428 rows. Calibration used `block_calibration_v2` only on cal500.

| Seed | no-local | legacy-local | global-area | Global − legacy | Global − no-local |
|---:|---:|---:|---:|---:|---:|
| 42 | 11.193118 | 11.512408 | 11.772070 | +0.259662, CI [−0.185173, +0.750971] | +0.578952, CI [+0.018721, +1.108646] |
| 43 | 11.790994 | 11.657596 | 11.768528 | +0.110932, CI [−0.322291, +0.534385] | −0.022466, CI [−0.525284, +0.488102] |

The global-minus-legacy point estimates are positive, but both conditional intervals include zero. The no-local comparison is inconsistent across seeds. This development screen does not support promotion or test export.
