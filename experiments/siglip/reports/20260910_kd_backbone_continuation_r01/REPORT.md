# GPU KD backbone continuation

The primary GPU comparison is **last4 candidate minus head control** on the fixed held rows. The independent GPU audit r02 passed: all four complete 4,988-row raw and binary replays are exact; scores, calibration and AP were independently verified. The earlier audit attempt failed before CUDA because of a launch-before-hash-binding race, recorded in `independent_audit/FAILURE.md`; it is not a producer-training failure.

## Primary GPU comparison

| seed | head control score | last4 candidate score | last4 − head | quality points Δ | defect points Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 13.899143 | 13.885877 | -0.013266 | -0.093967 | +0.080701 |
| 43 | 13.844084 | 13.971398 | +0.127314 | +0.076437 | +0.050877 |

The signs disagree across seeds: −0.013266 for seed 42 and +0.127314 for seed 43. This does not establish a stable continuation benefit. Conditional paired 95% intervals are [-0.166741,+0.158490] and [-0.060235,+0.307913]; both include zero.

## Quality AP and confusion

| seed | head raw / reconciled quality AP | last4 raw / reconciled quality AP | last4 − head raw / reconciled AP | head TP/FP/FN | last4 TP/FP/FN |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.771992 / 0.772125 | 0.781443 / 0.770692 | +0.009451 / -0.001433 | 318/126/139 | 327/155/130 |
| 43 | 0.775394 / 0.774901 | 0.783367 / 0.776337 | +0.007973 / +0.001436 | 307/113/150 | 333/151/124 |

Raw quality AP rises for both candidates; reconciled quality AP decreases for seed 42 and rises for seed 43. Raw and reconciled AP remain separate; no thresholds were refit for this report.

## Defect-level last4 − head decomposition

The competition defect block is `10 × support-weighted F1`; support shares below are computed on this fixed 3,003-row held set. “Points” sums exactly to the reported defect-points delta for each seed.

| target | support share | F1 Δ s42 | points s42 | F1 Δ s43 | points s43 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OUTPUT:abstract | 0.128636 | +0.004203 | +0.005407 | +0.003606 | +0.004638 |
| OUTPUT:artifacts | 0.046865 | +0.014118 | +0.006616 | +0.003120 | +0.001462 |
| OUTPUT:intersection | 0.011312 | -0.005710 | -0.000646 | +0.017918 | +0.002027 |
| OUTPUT:lowpoly | 0.119263 | +0.036342 | +0.043343 | +0.020272 | +0.024177 |
| OUTPUT:noisy | 0.274402 | +0.004093 | +0.011230 | -0.001475 | -0.004046 |
| OUTPUT:open | 0.058500 | +0.042205 | +0.024690 | +0.020270 | +0.011858 |
| OUTPUT:partial | 0.040724 | -0.011087 | -0.004515 | -0.016564 | -0.006746 |
| OUTPUT:scale | 0.011635 | -0.044608 | -0.005190 | +0.012325 | +0.001434 |
| OUTPUT:set | 0.100840 | +0.003053 | +0.003079 | +0.002611 | +0.002633 |
| OUTPUT:simple | 0.207822 | -0.001594 | -0.003313 | +0.006467 | +0.013440 |

## CPU KD40 reference

| seed | GPU head score | CPU KD40 reference score |
| --- | ---: | ---: |
| 42 | 13.899143 | 13.871080 |
| 43 | 13.844084 | 13.799161 |

The CPU KD40 reference uses the same original frozen descriptor input; it is descriptive context only. Execution/batching/precision and the additional GPU backbone updates differ, so it is not the matched primary control. The full8964 cache parity was already verified; this wording does not imply feature drift.

## Provenance and completed audit

Primary results: `output/results.json` SHA-256 `5773abd07755bb5ae03fb97dd2bfdc0cc38de1fda663646e978cedf5ab511301`. No metric, threshold, or source change was made here. Audit r02 is complete: `independent_audit_r02/results.json` SHA-256 `fe11f75d1cebc3d17a93b957bd285a28d424995b2a95700ebfc4970179df16a9`. Intervals condition on fixed predictions and reuse outer0 held; they do not account for the earlier experiment search.
