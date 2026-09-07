# Flat/smooth lowpoly probe r01

Completed descriptive CPU probe on 24 `lowpoly` and 24 `quality=1` meshes outside fold 0. Six canonical 64 px views compare face normals with area-weighted vertex normals.

The best univariate oriented ROC AUC is **0.694444** with AP **0.622125**, but its direction is reversed: selected lowpoly objects have a smaller difference. Meshes frequently duplicate vertices along seams, so smoothing by raw vertex index is not a valid final recipe. This run makes no classifier, F1, score, or leaderboard claim.

The exact invocation is in `command.txt`; fixed inputs are in `config.json`; measurements are in `results.json` and `features.csv`.
