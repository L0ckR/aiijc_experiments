# Flat/smooth lowpoly probe r02

Completed correction of r01: coincident normalized positions are welded at tolerance `1e-6` before smooth normals are accumulated. The same 24 `lowpoly` and 24 `quality=1` meshes are used.

The best oriented ROC AUC rises to **0.734375** with AP **0.744412**, but the direction remains reversed against the quality-good controls. The control set has a different face-count and semantic distribution, so the result is diagnostic rather than evidence for a useful expert. The next run matches controls by log face count.

The exact invocation is in `command.txt`; fixed inputs are in `config.json`; measurements are in `results.json` and `features.csv`.
