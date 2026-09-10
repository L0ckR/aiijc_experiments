# Uniform quality expert on original outer splits

The larger, partition-matched quality experts still do not improve stack7. All six CPU fits completed in **37.77 seconds**. Direct replacement of final quality yields pooled score **13.913035 / 13.885164** versus **14.252818** for stack7. This recipe is rejected for direct replacement; no fold-specific gating or seed selection is justified.

| Output | Quality F1 | TP | FP | FN | Total score | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Stack7 | 0.721585 | 1038 | 467 | 334 | 14.252818 | 0 |
| Expert seed42 | 0.687607 | 1007 | 550 | 365 | 13.913035 | −0.339783 |
| Expert seed43 | 0.684820 | 1006 | 560 | 366 | 13.885164 | −0.367654 |

| Outer fold | Score delta seed42 | Score delta seed43 |
|---:|---:|---:|
| 0 | +0.034338 | +0.006178 |
| 1 | −0.498125 | −0.372262 |
| 2 | −0.499595 | −0.697512 |

The tiny fold0 positives do not override the pooled result. Raw quality AP is 0.735093/0.741068, while the official metric uses binary quality F1. All ten stack7 defect bits remain exact; their weighted F1 is 0.703697, so every score delta comes from quality.

Each seed runs one fixed eight-epoch quality-only head per original outer fold: development sizes 3976/4025/3974, calibration sizes 1985/1974/1994, held sizes 3003/2965/2996. Frozen six-view DINO and SigLIP features are normalized separately, concatenated and divided by sqrt(2). Geometry filling/scaling and positive weights use only that fold's development rows. Direct quality thresholds use only its calibration rows. All 8,964 held predictions appear exactly once per seed.

All six checkpoints and raw cal/held predictions, plus training provenance and exact CPU reload checks, were saved before calibration. All six recipes and binary outputs were saved before final held metrics. This refers to the role within each outer fold: rows held in one fold may legitimately be development rows in another. The full canonical eleven-column labels exactly match the nested baseline archive.

The experiment trains six single-output specialists and evaluates an ensemble splice; **these are not single eleven-output model scores**. Frozen representations and existing outer partitions have prior research history. This is neither pristine validation nor a leaderboard result. The negative result is specific to this head and recipe, not proof that all quality experts or synthetic data are ineffective.

Independent completion [audit v3](independent_audit_v3/REPORT.md): **PASS**, all twelve calibration/held raw tensors replay exactly (`max_abs=0`) with CPU4 and original batch64 boundaries. Dev-only scalers and class weights, initialization, orders, saved thresholds/binaries, AP/F1/confusions and scores are independently checked. Conditional paired 95% intervals for the score deltas are [−0.493952, −0.179814] and [−0.531739, −0.206315]. Both exclude zero.

Earlier verifier v1 failed because its own visual tensor became float64; v2 used a different CPU thread context and a raw tolerance. These auditor issues are preserved. The v3 correction restores the original context, requires exact equality, and changes no training artifacts.

Primary sources: [results](output/results.json), [training provenance](output/training_runs_before_calibration.json), [configuration](config.json), [experiment card](experiment.json).
