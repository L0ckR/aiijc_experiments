# Production defect F1 weights: completed

Fixed coarse simplex-grid fitting of per-label weights and thresholds on complementary 2/3 partitions; evaluated on the remaining 1/3. Quality binaries remain exactly the saved production output. The production zero control replayed exactly.

| Arm | Score | Delta vs production | Paired 95% CI |
|---|---:|---:|---|
| Production | 14.389713 | — | — |
| simplex3  | 14.326359 | -0.063353 | [-0.118372, -0.019154] |
| simplex4_text 42 | 14.330295 | -0.059418 | [-0.112014, -0.012259] |
| simplex4_text 43 | 14.334907 | -0.054806 | [-0.105282, -0.013170] |

All pooled contrasts are negative. No candidate promoted; no full refit, test export, or leaderboard action. These are reused fold0 development comparisons; text seeds share the same evaluated objects. The 500-draw paired intervals do not include uncertainty from previous recipe selection.

All 48 fitted weight/threshold records, support counts, and nine partition metrics are in `results.json`; fit/evaluation IDs are in `splits.npz`, and raw mixtures plus held binaries are in `predictions.npz`. Runtime: 11.105 seconds. Four synthetic tests passed before execution. Pinned runner, config, and tests verified unchanged after completion.
