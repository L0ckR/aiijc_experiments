# PointNeXt local-head: fixed screen decomposition

This is a read-only decomposition of the saved `screen1021` predictions from
`20260910_pointnext_local_head_r01`. It changes no checkpoint, probability,
threshold, or calibration recipe. The score is exactly
`10 × quality F1 + 10 × support-weighted defect F1`; each listed component is
therefore additive and its deltas sum to the recorded score delta.

## Head-level comparisons

| Seed | zero | mean | local | mean−zero | local−zero | local−mean |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 13.258241 | 13.489784 | 13.806950 | +0.231542 | +0.548708 | +0.317166 |
| 43 | 13.246770 | 13.552035 | 13.551656 | +0.305265 | +0.304886 | −0.000379 |

The local-token contrast is positive for seed42 and essentially zero/slightly
negative for seed43. It is not a promoted frozen recipe or evidence for a new
blend.

For local−zero, quality supplied the largest contribution: `+0.404957`/
`+0.257973` (seeds42/43). The largest two-seed-consistent defect contributions
were abstract `+0.047581/+0.025714` and noisy `+0.022882/+0.030451`; lowpoly
was negative `−0.008306/−0.017732`, and partial was negative
`−0.013722/−0.057097`. Thus the source gain is primarily the separately
calibrated quality binary, with modest, mixed defect effects.

## Stable per-label observations: local−zero

“Stable” below means the displayed sign occurred in both fixed seeds. It does
not mean an independently validated effect.

| Label | Δ raw AP 42 / 43 | Δ F1 42 / 43 | local TP/FP/FN 42 | local TP/FP/FN 43 |
|---|---:|---:|---:|---:|
| abstract | +.026096 / +.030212 | +.036988 / +.019989 | 105 / 47 / 32 | 97 / 36 / 40 |
| noisy | +.003926 / +.001925 | +.008346 / +.011106 | 258 / 52 / 34 | 250 / 41 / 42 |
| set | +.011219 / +.020571 | +.005867 / +.071230 | 79 / 70 / 28 | 70 / 35 / 37 |
| quality | +.003056 / +.010415 | +.040496 / +.025797 | 112 / 44 / 45 | 107 / 39 / 50 |
| lowpoly | +.000352 / +.002630 | −.006965 / −.014870 | 85 / 68 / 42 | 82 / 75 / 45 |
| partial | −.025340 / +.003386 | −.033985 / −.141414 | 18 / 5 / 25 | 14 / 6 / 29 |

`simple` had F1 gains in both seeds (`+.003091/+ .009742`) but raw AP fell in
both (`−.028890/−.011719`), so it is not included as a jointly directionally
consistent AP/F1 signal.

## Quality transitions and one-defect negatives

Local−zero changed quality decisions as follows:

| Seed | true-good recovered / lost | false-good added / corrected |
|---|---:|---:|
| 42 | 12 / 6 | 9 / 16 |
| 43 | 1 / 9 | 3 / 30 |

There are 726 screen objects with exactly one gold defect. Among these, the
largest groups are noisy (242), simple (158), abstract (95), and lowpoly (92).
For lowpoly-only negatives, local−zero corrected 6/8 false-good decisions and
added 4/3 false-good decisions (seeds42/43); for noisy-only negatives it
corrected 1/5 and added 3/0. These counts are descriptive compositions of
already calibrated decisions, not a neighbour-coverage or causal mechanism.

## Provenance and limits

[analysis.py](analysis.py) reads only the saved `predictions.npz`, original
screen IDs and labels. It asserts score-contribution sums equal each score
delta. Inputs and their SHA256 values are in [results.json](results.json).

This screen was reused during development. Each arm has its own already-frozen
calibration500 recipe, so transition counts include both learned probabilities
and that fixed arm-specific threshold recipe. No fit, threshold optimization,
model choice, source blending, refit, test inference, or submission occurred.
