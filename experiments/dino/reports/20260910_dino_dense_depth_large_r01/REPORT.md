# DINO depth comparison on5461 training objects

Completed four paired models; independent GPU audit PASS. Increasing train and optimizer updates jointly changes the experiment. Original fold0 has prior development history.

| Seed | Last4 score | All12 score | Full11 delta | Fixed defect10 splice delta |
|---:|---:|---:|---:|---:|
| 42 | 13.267478050 | 13.502640427 | +0.235162377 | +0.109019204 |
| 43 | 13.368228656 | 13.284426201 | -0.083802455 | +0.060852238 |

The primary full11 effect changes sign; both conditional95% intervals include0. Keep all models/evidence, but do not promote all12 as a reliable standalone gain or automatically refit it. The secondary defect splice retains last4 final quality and substitutes all10 final all12 defect bits. Its point estimates are positiveboth, but one interval includes0; it combines two models and is not evidence of >19 or LB improvement.

All checkpoints received2049 successful optimizer updates with0 skips. All4×3503 independent GPU probability replays were exact, geometry normalization was fit only on train5461, and the cal500 recipes/held3003 scores replayed correctly. Source and config bytes remained unchanged.

See [independent audit](independent_audit/REPORT.md) for exact confusion counts, calibration, lineage and conditional2000-bootstrap intervals.

A separate [same-held scaling analysis](data_scaling_analysis/REPORT.md), using unchanged historical and new recipes on identical3003 IDs, gives large-minus-old +.441373/+.679411 for last4 and +.939105/+.769329 for all12. All four quality and weighted-defect terms improve. Root fixed-recipe and manual-metric replay PASS. This compares larger train plus more updates plus refit preprocessing, not data alone; it does not change the mixed depth-comparison conclusion.
