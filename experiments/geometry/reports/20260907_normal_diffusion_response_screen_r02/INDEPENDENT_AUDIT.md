# Independent audit: PASS, no promotion

All six saved probability runs reproduce cal500 alpha/rule/thresholds exactly and screen1021 score, per-label F1 and AP within1e-12. Per-arm NPZ arrays match the combined prediction artifact and fixed package IDs/labels.

Scaler means and standard deviations replay bit-exactly using only first1553 training rows. Each view has eight channels: three raw summaries then five response ratios; raw-only zeros channels3–7 separately in every view. Raw-channel standardized values have the same scaling in both arms. Checkpoints confirm identical initialization hashes and training permutations within each seed.

Primary response-vs-raw score deltas: {'42': 0.03219508236237445, '43': -0.018881199461423748}. No promotion. Per-label diagnostic exactly replays: lowpoly/set F1 improve in both seeds against both controls, while intersection/open AP improves; these are different labels, so there is no jointly supported F1+AP expert here. The screen is reused development and seeds share evaluated objects. No new labels or training were used for this audit.
