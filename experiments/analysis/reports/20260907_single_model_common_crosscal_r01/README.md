# Common single-model cross-calibration

Completed CPU-only saved-probability rescore, no training. Existing calibration_splits (3 parts, multilabel stratification seed2026) independently inside each original fold. Thresholds fit only calibration rows. Fixed raw quality alpha1, no quality-consistency blend and no alpha/rule/grid selection. Consequently these scores are NOT exact replays of historical optimize_quality_blend scores.

| Candidate | Originalfold | Rows | Score |
|---|---:|---:|---:|
|SigLIP metric|0|3003|14.332081545|
|SigLIP reflection epoch1|0|3003|14.239258726|
|DINO BCE|1|2965|14.321250821|
|DINO BCE|2|2996|14.129117819|

Reflection minus metric on the samefold0: −.092822819, paired conditional500-bootstrap95% [−.286767988,.139205330]. CI conditions on saved predictions and calibration, not training/checkpoint-selection uncertainty. This does not support reflection promotion under this fixed protocol; neither demonstrates a general reversal of the historical calibrated experiment. The changed treatment of quality can change ranking.

Exact per-label F1/support/weighted score contribution and three partition metrics/thresholds are in results.json; aligned IDs/labels/binaries saved in predictions.npz. Metric definition10qualityF1+10supportweighted10defectF1. Each row held exactly once; no cal/held overlap. Raw predictions finite and IDs exactly match original fold.

No verified reflectionepoch1 fold1 source was located; none fabricated or replaced by another model. DINO folds1/2 differ in sample composition and cannot be ranked directly against SigLIPfold0. All source checkpoints were previously selected using development data, so this is not pristine independent validation. No >19 result and no new leaderboard estimate. Path familyanalysis follows explicit parent request; central registration parent-owned.
