# Independent completion-audit preparation

Prepared while the four-fit CPU producer was running. No production audit, calibration/screen target read, inference result, timing conclusion, or promotion decision is claimed.

The auditor gates on all four terminal records and both staged manifests, pins source/module/config/all all inputs, verifies train-only geometry preprocessing, recomputes float32 positive weights and the quality rule, reproduces fixed 40-epoch orders and profile diagnostics, and checks 1000 actual updates plus shared initialization per seed. It then performs deterministic CPU4/inter-op1 B64 sigmoid replay for all four checkpoints across all 1521 calibration+screen rows; exact equality is required.

Calibration500 recipes are independently refit and must equal the four saved recipes. `apply_block_calibration_v2` outputs are required to be `int8` and exactly equal the frozen binaries. Frozen hashes are checked before screen labels are opened. Final checks use independent NumPy official F1/support-weighted score, raw/reconciled AP, quality and weighted-defect contributions, and 2000 paired bootstrap replicates for each seed.

The executed producer has a metadata collision in each comparison: `paired_ci` overwrote training seed 42/43 with bootstrap seed 20260952/20260953. Source and producer results remain immutable. The auditor maps `training_seed = stored seed - 20260910`, verifies that mapping against checkpoint and metric keys, and records `training_seed` and `producer_bootstrap_seed` as separate fields in its independent result.
