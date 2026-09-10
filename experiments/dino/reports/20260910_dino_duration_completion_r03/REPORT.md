# DINO duration completion, r03

Both fixed endpoints completed. This run preserved the already trained six-epoch seed42 from failed r02 and trained only the missing seed43 with the original configured stochastic recipe. Original r02 remains failed; its early scalar-gradient comparison is not retroactively passed. New r03 was registered before either final score was inspected.

| Seed | Three epochs / cosine3 | Six epochs / cosine6 | Total delta | Quality points delta | Defect points delta |
|---|---:|---:|---:|---:|---:|
|42|13.267478|13.382772|+0.115294|+0.039565|+0.075729|
|43|13.368229|13.411618|+0.043390|-0.014811|+0.058201|

Single DINO-B model, last four blocks trainable, original336 normal-map views and geometry; train5461/cal500/held3003. Each endpoint has4098 successful optimizer updates and0skips. Source warm40heads and geometry were reused. Both producer checkpoint replays are actually maxabs0. All raw endpoints preceded calibration and frozen binaries preceded held scoring. Actual session99573 exited0; new-run timer1114.25s includes replay of preserved42; its899.68s original training was not rerun. Fresh43 training907.17s.

This compares duration **and** cosine trajectory, not an isolated extension of the original schedule. Total gains are modest and positive for both seeds; defect contributions are positive for both, quality is slightly negative for43. Retain the completed pair and defect evidence; do not select only42 or infer a monotonic benefit of more epochs. The current development holdout has been used repeatedly.

Independent audit PASS, exit0,181.69s. Both3503-row GPU raw replays actually have maxabs0 and exact binaries. Real image bytes, preserved/new checkpoint provenance, manual counts/F1/AP and calibration verified. Paired2000 conditional95% total intervals: seed42 [−0.127059,+0.347684], seed43 [−0.198925,+0.275420]; both defect intervals also cross0. Preserve positive point estimates, but no statistically clear duration improvement or production promotion follows.

Primary: [results.json](results.json), [fixed_contrasts.json](fixed_contrasts.json), [source/config/command](experiment.json). Parent methodological revision: [critic scope correction](../20260910_dino_duration_large_r02/adversarial_review/REPRODUCIBILITY_SCOPE.md).
