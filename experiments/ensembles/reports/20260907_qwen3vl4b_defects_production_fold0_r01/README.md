# Qwen3-VL 4B defect splice on production fold0

Completed on 3,003 reused fold0 development rows. The actual stat10 production replay is exact at score `14.389713`. Quality and every nonselected output are bitwise unchanged in every arm.

| Seed | Fixed arm | Score delta |
|---:|---|---:|
| 42 | abstract_only | -0.007377 |
| 42 | set_only | -0.007077 |
| 42 | joint | -0.014453 |
| 43 | abstract_only | -0.005035 |
| 43 | set_only | -0.005635 |
| 43 | joint | -0.010670 |

Primary joint result:

- Seed 42: `-0.014453`, conditional bootstrap 95% CI `[-0.035292, +0.005904]`.
- Seed 43: `-0.010670`, conditional bootstrap 95% CI `[-0.027817, +0.006522]`.

The fixed 10% Qwen3 splice does not pass the gate: both seed deltas are negative and both conditional intervals cross zero. Abstract and set each also reduce score separately. This does not support test export or an LB claim. Fold0 and the label choice were reused during development, and the two heads share features and evaluation rows.

The first invocation stopped before any metric because the trusted local NPZ stores IDs as object-dtype Python strings. `runner_preflight_failed.py` and `preflight_failure.log` preserve that revision. The registered loader-only revision permits pickle for this local artifact, then rejects non-1D or non-string IDs before alignment.

Independent replay in `independent_audit.json` verified all eight arms, the exact held partition, metric values, unchanged frozen outputs, and bootstrap intervals.
