# Same-held DINO depth comparison: 1553 versus 5461 training rows

This is a read-only comparison on the exact original fold0 held cohort of 3003
objects. It uses saved raw probabilities and already-calibrated saved binaries;
there is no new inference, threshold fit, calibration, model fit, or seed
selection.

## Coverage and split checks

The comparison is feasible. Historical DINO prediction artifacts are split as
`screen` calibration500+screen1021 (1521 rows) and `extended` remaining5890,
not as a single 8964-row file. Their union has 7411 unique IDs, exactly the
canonical 8964 set minus historical train1553. The large fold0 held3003 has
**zero** intersection with that old train1553, so all 3003 have exactly one
saved old prediction and one saved large prediction per seed/depth.

| Check | Result |
|---|---:|
| old train / old calibration / screen | 1553 / 500 / 1021 |
| old prediction coverage | 7411 = calibration+screen+extended |
| large train / calibration / held | 5461 / 500 / 3003 |
| large held equals canonical fold0 | yes, 3003 IDs |
| old calibration ∩ large calibration | 500 IDs |
| old train ∩ large held | 0 IDs |
| large train ∩ large calibration / held | 0 / 0 IDs |

Thus old and large arms use the same calibration500 IDs and the same held3003
IDs. The larger training regime has 5461 rather than 1553 fit rows and 2049
rather than 585 recorded optimizer updates; it also refits training-only
preprocessing. This is a combined larger-training-regime contrast, **not** a
causal estimate of data quantity alone.

## Fixed same-held results

| Seed | Depth | old 1553 score | large 5461 score | Δ score | Δ quality F1 | Δ weighted defect F1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 4 | 12.826105 | 13.267478 | +0.441373 | +.010963 | +.033175 |
| 42 | 12 | 12.563536 | 13.502640 | +0.939105 | +.053175 | +.040736 |
| 43 | 4 | 12.688818 | 13.368229 | +0.679411 | +.037150 | +.030791 |
| 43 | 12 | 12.515097 | 13.284426 | +0.769329 | +.041695 | +.035238 |

Every pair uses its own historical frozen calibration recipe and stored binary
output. The result is therefore an official saved-output comparison on a common
cohort, not a re-calibrated counterfactual.

The largest additive score-contribution increases are quality: depth4
`+.109627/+ .371498`, depth12 `+.531748/+ .416948` (seed42/43). Lowpoly is
positive in all four contrasts: `+.065989/+ .119449` at depth4 and
`+.105817/+ .163854` at depth12. Abstract is also positive in all four:
`+.084026/+ .058293` and `+.085389/+ .084452`. Full per-label raw AP, F1,
TP/FP/FN, support-weighted contribution, and exact deltas are in
[results.json](results.json); each contribution vector is independently
asserted to sum to its score delta.

## Limits

The old screen and extended artifacts, original fold0 labels, and large run
have development history. The contrast does not establish external
performance, an architectural effect, or an isolated benefit from extra data:
fit size, update count and fit-only preprocessing changed together. No new
model recipe, promotion, splice, blend, refit, test inference, or submission
follows from this analysis.

[analysis.py](analysis.py) records exact source paths and verifies every ID
union, fold partition and schema before extracting held labels. Contribution sums are checked after metric computation.
SHA256 pins for all source prediction files and configs are in
[results.json](results.json).

[Wording correction](CORRECTION.md): the source results limitation about different calibration IDs is inaccurate; same500 IDs and order are independently verified. Source/result bytes were retained. [Root verification](root_verification.json) also replays all stored binary recipes and manual score contributions.
