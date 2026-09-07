# Flat/smooth lowpoly probe r04

Completed expanded face-count-matched gate on 96 `lowpoly` and 96 unique non-lowpoly meshes outside fold 0. The recipe is the welded six-view normal comparison that looked promising in r03.

The larger sample does not retain r03's result: best oriented ROC AUC is **0.661296** and AP **0.576163**. The small 24+24 result was therefore not stable enough to justify a trained lowpoly expert. This feature recipe is rejected without a classifier, blend, score, or leaderboard trial.

The exact invocation is in `command.txt`; fixed inputs are in `config.json`; measurements are in `results.json` and `features.csv`.
