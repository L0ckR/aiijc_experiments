# Independent base-submission audit

**PASS.** A fresh byte/schema check identifies the current base as `experiments/ensembles/reports/20260909_stack7_full_refit_r01/submission.csv` with SHA-256 `b158856d899c637cff7728d6ef8c53b9941af14b670ada1d134fb4ab3a33dab3`. It has 669 unique IDs in the exact `data/submission.csv` order, the expected 11 target columns, and only binary values. The saved `submission_predictions.npz` has the same IDs and exact binary matrix; its SHA-256 is `37de720b3b61ce7b502d86d73d87ec8e9959ab59546659934fd4cc1e14984b33`.

The leaderboard record binds this exact CSV to the user-reported **14.59367**. The report has five-decimal precision and no platform timestamp or quality/defect decomposition.

All inputs pinned by `export_config.json` still match their recorded hashes. Exact re-export is available by copying that config to a new config, changing only `output`, `raw_output`, and `export_metadata` to fresh paths, running `scripts/export_refit_seven_stack.py`, and requiring the new CSV hash to equal the reference. The historical output must remain untouched.

## Evidence boundary

This check freshly verified the CSV, template order, raw export, metadata, leaderboard binding, and every export-input byte. It did **not** rerun model inference or checkpoints. The seven producer replays, meta replay, calibration replay, and 27 exact checkpoint hashes are inherited from `experiments/ensembles/reports/20260909_stack7_full_refit_r01/COMPLETION_AUDIT.json` (SHA-256 `4ff20236a24a5d461279cf9edc2380e19aa9a478496a790b8375bcede42982e3`, recorded status PASS). They are reported as inherited evidence rather than independently recomputed here.

A future 157-row common-calibration mixture can be evaluated without direct label overlap between fitting and the 3,003-row held set, but its small and nonstandard calibration cohort makes it screening evidence only; it must not trigger automatic promotion.
