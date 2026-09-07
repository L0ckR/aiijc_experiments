# Independent feature and CPU-protocol audit

Reviewed pinned `scripts/benchmark_3d_paqa_features.py`, SHA256 `f328ffd73383692150c9fb6ddd908887cdf23a71f5b02de0e80700c73a978d99`. No source modifications or new accuracy measurements were performed.

## Inputs and pretrained provenance

Actual cache SHA256 is `f953307b68204d5e27fdff97fe078cf463f5a429c2891860508a83f0f00c0231`. Its 3074 item IDs exactly equal manifest train1553/calibration500/screen1021 concatenation. Embeddings float32[3074,512] and scores float32[3074,6] are finite, have zero constant columns and 3074 distinct rows each. Minimum column standard deviation is 0.742198 for embeddings and 0.363052 for scores. This verifies usable numerical variation, not task relevance.

The extractor reused the original strict-load helper with official checkpoint SHA256 `da6f1f24d63ccf2c80a1afee4b640a2f234494bae670ac9bb0c125d7f6363222`, HF revision `ca2df252ff6e9d67d99c4b72fd6185dae8df8da4`, and official head-config SHA256 `f0081549aed53179cd927d222ba06cf6abca3f354459c1d19847a8ecef8e8e4f`. This is the original backend, not Native r02. Features are approximately reproducible under the recorded r03 gate; bitexact reproduction is not claimed. Upstream Objaverse membership overlap is unknown and not excluded by UUID names.

## Selected baseline alignment

Selected baseline files contain probabilities[3074,11] and calibration parameters but no ID array. Their actual hashes are `8cab72ff600ecae397dd6494f345cc4cef662ec98de39de1054444e3d663726a` (42) and `3da774ef16cfb306031216a84b3897fe3479e52c91dbdb4f9058241c7088ee2b` (43). These exactly match the sources recorded by `experiments/siglip/reports/20260907_siglip_selected_unseen_replay_gate_r03/results.json`, whose manifest SHA256 is the same `6fe57dda079c6d9ac2402a8c9c924f4a1865c394a11fa3787a884bd7d4b8bc4f` and whose all3074 raw replay delta is zero for both seeds, with exact binaries. Thus provenance supports order; the benchmark itself checks only shape and expected baseline score, not a baseline ID array.

## Fixed training and calibration

Three single heads are predeclared: 6-score logistic regression, 512-embedding+6-score logistic regression, and 6-score CatBoost. StandardScaler fits only first1553 rows; LR and CB fit labels only on those rows. Calibration uses only next500; final1021 are scored. No hyperparameter or heldout selection occurs inside the runner. LR uses fixed C=.1/balanced/liblinear; CB uses 400 trees/depth4/lr.05/l2=5/balanced. Two baseline seeds share the same three learned PAQA heads and evaluation rows; they are not independent datasets or repeated PAQA training evidence.

For 90/10 quality-only blends, defect source and thresholds remain baseline and exact defect binaries are asserted. For defect-only blends, quality source (including its own reconciliation inputs) remains baseline and exact quality binaries are asserted. Quality and defect calibration are separately implemented in `src/block_calibration.py`. The quality AP diagnostic uses the raw quality probability, while binary quality/F1 uses the reconciled probability; those should not be conflated.

The expected control scores 13.625639349275325/13.546129700983231 are asserted at execution. This audit does not independently claim those scores were reproduced before the benchmark results exist. At initial inspection the prepared config still pointed to r02 with null cache hash; parent was notified to pin r03 plus actual hash before execution.

## Interpretation boundary

Protocol review passes with the provenance qualification above. Accuracy promotion remains pending measured results. Screen1021 is reused development data; 1000-draw paired intervals are conditional on already fixed predictions/calibration and do not account for model or recipe selection. Strong-head comparison is not actual production-blend or leaderboard confirmation.
