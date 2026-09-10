# Frozen warm-head CPU control

Two saved `warm_{42,43}.pt` checkpoints were strict-loaded as `FrozenViewHeadV2(1536,766)` and evaluated on the exact source calibration500/held3003 partition using raw cached DINO descriptors (no L2 renormalization) and checkpoint-saved fit-only geometry preprocessing. Both checkpoint reload raw replays were exact before calibration labels. Each fixed block-v2 recipe was then fit once on the same calibration500 and frozen before held labels.

| seed | warm score | quality F1 | weighted defect F1 | warm − saved last4 | warm − saved all12 |
|---|---:|---:|---:|---:|---:|
| 42 | 12.957885 | 0.645514 | 0.650274 | -0.309593 | -0.544756 |
| 43 | 13.183428 | 0.672986 | 0.645357 | -0.184800 | -0.100998 |

This is a frozen cached-DINO control against already saved image-fine-tuned binaries. It does not isolate the effect of update count because cache/backbone and numerical paths differ, and the held data have development history. It does not authorize a refit, blend, or submission.
