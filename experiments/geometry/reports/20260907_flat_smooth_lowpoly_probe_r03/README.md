# Flat/smooth lowpoly probe r03

Completed face-count-matched diagnostic on 24 deterministic `lowpoly` meshes and 24 unique non-lowpoly controls outside fold 0. Each control is the nearest available object in log face count. Rendering uses the welded flat/smooth normal recipe from r02.

The strongest univariate feature has the expected direction with ROC AUC **0.751736** and AP **0.793467**. This is enough to advance the feature family to a larger split-isolated classifier screen. The sample is small and label-stratified, so this run makes no F1, challenge-score, blend, or leaderboard claim.

The exact invocation is in `command.txt`; fixed inputs are in `config.json`; measurements are in `results.json` and `features.csv`.
