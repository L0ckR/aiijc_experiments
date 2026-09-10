# Same-held DINO large error profiles

This read-only analysis compares the already saved old-1553 and large-5461 DINO predictions on the same original fold-0 held set of 3,003 objects. It reports all four prespecified pairs: depth 4 and 12, seeds 42 and 43. No model, threshold, calibration recipe, probability, or binary prediction was recomputed.

Quality false positives mean a truly bad object was predicted good. Of the 2,546 truly bad held objects, 2,149 have one true defect and 397 have multiple defects. Large-model quality false-positive rates were higher in every fixed comparison:

| Pair | singleton old → large | multi-defect old → large |
|---|---:|---:|
| depth4 / seed42 | 7.72% → 9.03% | 7.81% → 11.84% |
| depth4 / seed43 | 7.45% → 7.54% | 8.56% → 9.57% |
| depth12 / seed42 | 6.38% → 8.93% | 6.80% → 12.34% |
| depth12 / seed43 | 4.93% → 10.28% | 5.54% → 12.34% |

The concentration is therefore not confined to rare multi-defect profiles: it also appears among the large singleton stratum. It is nevertheless proportionally larger for multi-defect objects in each pair. The exact-profile table in `output/results.json` retains all observed profiles and their denominators; it was not used to choose a model or a profile-specific remedy.

For the 457 truly good objects, large models also rescued old quality false negatives while losing some prior correct calls: rescue/loss counts were 61/31, 62/32, 93/17, and 109/12 in the same pair order. These transitions conserve the good support with `both_correct` and `both_good_FN`; they do not establish that changed training size caused either effect.

A practical implication is to retain the joint quality/defect calibration and inspect any proposed quality replacement for false-good regressions across both singleton and multi-defect strata. This result does not identify a causal training-data effect: the regimes also differ in updates and fit preprocessing, and the held objects have development history.

Validation: for every pair, summed quality FP counts match between the disjoint cardinality rows and the full exact-profile table; good-transition cells sum to 457.

## Quality confusion breakdown

The following derives only from the completed `output/results.json`; [report_breakdown.py](report_breakdown.py) does not load predictions or labels. True-good support is 457 in every pair.

| pair | old TP / FP | large TP / FP | old precision → large | old recall → large |
|---|---:|---:|---:|---:|
| depth4 / seed42 | 319 / 197 | 349 / 241 | 61.82% → 59.15% | 69.80% → 76.37% |
| depth4 / seed43 | 307 / 194 | 337 / 200 | 61.28% → 62.76% | 67.18% → 73.74% |
| depth12 / seed42 | 283 / 164 | 359 / 241 | 63.31% → 59.83% | 61.93% → 78.56% |
| depth12 / seed43 | 264 / 128 | 361 / 270 | 67.35% → 57.21% | 57.77% → 78.99% |

| singleton true defect | support | d4/s42 old→large | d4/s43 old→large | d12/s42 old→large | d12/s43 old→large |
|---|---:|---:|---:|---:|---:|
| abstract | 287 | 5→1 | 4→1 | 3→1 | 1→4 |
| artifacts | 56 | 5→6 | 7→5 | 5→6 | 5→6 |
| intersection | 9 | 1→3 | 4→4 | 2→2 | 2→2 |
| lowpoly | 268 | 48→62 | 55→49 | 34→53 | 38→62 |
| noisy | 700 | 39→53 | 26→32 | 21→44 | 16→43 |
| open | 57 | 1→6 | 1→4 | 5→3 | 0→7 |
| partial | 73 | 4→7 | 7→8 | 4→7 | 3→8 |
| scale | 7 | 0→1 | 0→0 | 0→3 | 0→2 |
| set | 214 | 17→14 | 19→12 | 15→18 | 9→18 |
| simple | 478 | 46→41 | 37→47 | 48→55 | 32→69 |

Quality recall rose in all four pairs. Precision fell in three and rose only for depth4/seed43 (61.28% to 62.76%). The visibly consistent singleton pattern is `noisy`: false-good calls increase in all four comparisons (39→53, 26→32, 21→44, 16→43). The small-support singleton `intersection` and `scale` rows have supports 9 and 7 respectively, so their counts are retained descriptively and should not drive a specialized rule.

These observations describe changed final binary calls under existing fixed recipes. They do not attribute the pattern to training-row count, epochs, preprocessing, or a changed threshold, and they do not select a defect-specific intervention.
