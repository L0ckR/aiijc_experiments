# Disagreement-gated DINO quality experiment

This CPU experiment used exact saved r02 `same_label_7source_s42/s43` predictions as the baseline. Defect decisions never changed. For every outer fold and seed, the disagreement cutoff was the fit-only 80th percentile across seven OOF quality probabilities. Models and scalers used fit rows only. One threshold was chosen by whole-calibration quality F1 with fixed baseline decisions outside the gate; leaving the complete baseline unchanged was an explicit calibration option. Held rows were read once.

| Arm | Seed 42 Δscore | Seed 43 Δscore |
|---|---:|---:|
| gated seven-quality-logit LR | −0.023065 | −0.069069 |
| gated quality logits + DINO view distribution | −0.033786 | −0.054721 |
| direct DINO increment over quality-only gate | −0.010721 | +0.014348 |

All four baseline comparisons have conditional bootstrap intervals containing zero. The DINO increment is inconsistent across seeds and also has intervals containing zero. Calibration selected the expert rather than leave-baseline in all six partitions for both arms, but these choices did not transfer to held data.

The exact baseline scores replay as 14.479187 and 14.476178. The quality-only arm changes 200/140 quality rows; the DINO arm changes 198/127. Results, per-partition gate sizes, calibration selections, held FP/FN transitions, source hashes, and predictions are saved in `results.json` and `predictions.npz`.

The hypothesis is rejected. The earlier large oracle ceiling inside disagreement does not translate into a usable correction from global DINO view-distribution features. This closes the cheapest full-OOF cached version of the idea; it does not test unavailable local patch features.
