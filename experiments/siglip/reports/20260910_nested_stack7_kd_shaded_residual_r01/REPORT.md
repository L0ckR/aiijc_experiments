# Shaded-CLIP residual on nested SigLIP KD

The immutable 12-fit run completed in 721.88 seconds. All six zero controls passed their required exact raw and calibrated-binary replay against the saved original Stack7-KD run; all twelve checkpoint CPU replays had maximum absolute error 0. The independent audit has passed all twelve full raw/binary replays and independently checked calibration, metrics, AP and paired intervals.

## Pooled outer-held results

| seed | zero score | shaded score | shaded − zero | quality F1 Δ | weighted defects F1 Δ | conditional 95% score CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 13.921632 | 13.918321 | -0.003311 | +0.000661 | -0.000992 | [-0.062937, +0.060717] |
| 43 | 13.865476 | 13.950573 | +0.085097 | +0.004629 | +0.003881 | [-0.002196, +0.168210] |

The two seeds do not give a stable positive result: seed 42 is essentially flat/slightly negative, and the seed-43 interval includes zero. The run does not establish a promotion or submission change.

## Outer comparisons

| outer | seed 42 score Δ | seed 43 score Δ | seed 42 quality/defect F1 Δ | seed 43 quality/defect F1 Δ |
| --- | ---: | ---: | --- | --- |
| 0 | +0.037100 | +0.084083 | +0.004077 / -0.000367 | +0.005062 / +0.003346 |
| 1 | -0.083684 | +0.150640 | -0.004602 / -0.003767 | +0.013930 / +0.001134 |
| 2 | +0.046447 | +0.029483 | +0.003186 / +0.001459 | -0.004252 / +0.007200 |

## AP and quality counts

The raw-AP deltas in canonical target order are, for seed 42: `[+0.001903, +0.002891, -0.004872, +0.002603, -0.000862, -0.002900, +0.002310, +0.004803, +0.000399, -0.000181, +0.002752]`; for seed 43: `[+0.000600, -0.000964, -0.002591, +0.000663, -0.000864, +0.001110, -0.000597, +0.013390, +0.000114, -0.001308, +0.002711]`. Raw quality AP is positive in all six outer/seed comparisons; reconciled quality AP is positive in only three. Reconciled AP is saved separately and was not substituted for raw AP.

| seed | zero quality TP/FP/FN | shaded quality TP/FP/FN |
| --- | --- | --- |
| 42 | 1065 / 591 / 307 | 1066 / 590 / 306 |
| 43 | 1024 / 525 / 348 | 1005 / 471 / 367 |

Thus the seed-42 quality change is one additional TP and one fewer FP/FN; seed 43 reduces FPs by 54 while losing 19 TPs and adding 19 FNs. These are descriptive consequences of each fixed calibration recipe, not a threshold-selection result.

## Provenance and limits

Primary measurements are [results.json](output/results.json), with raw predictions, frozen binaries, and calibration recipes staged before later label roles. Their SHA-256 values are `d3a741…` (raw), `4860f9…` (binaries), `12f3b4…` (recipes), and `56881f…` (predictions). The comparison uses reused nested outer-fold development data. The shaded arm is a joint classifier over frozen SigLIP and shaded-CLIP; the zero control bypasses shaded-CLIP. No encoder was fit. The [independent audit passed](independent_audit/REPORT.md); no model promotion or submission is justified by this mixed result.
