# Native Stack7 validation parity proof

Status: **PASS** (source-only and synthetic numerical checks; no model fitting).

`validation.py` derives the original seed-42 outer folds from `TRAIN_LABELS` in raw CSV order, then switches to sorted canonical IDs. Its three dev/cal/held partitions and nine inner fit/validation partitions match the historical nested-r02 split artifact exactly. Full refits, base OOF deployment fitting, and deployment labels all use sorted canonical training IDs. Submission columns remove the internal `OUTPUT:` prefix.

The inline block-v2 calibration, application, challenge metric, and same-label logistic meta prediction were compared to the project reference implementations on deterministic synthetic arrays. Calibration recipes and binary outputs were exact; metric fields were equal within `1e-14`; meta probabilities differed by less than `2e-16`.

The source supports separate CPU/GPU notebook cells by merging `run_nested_sources(..., sources=..., jobs=...)` mappings and `run_full_refits(..., sources=..., parts=...)` mappings. Final assembly fails unless all seven full-refit sources exist.

This proof does not exercise any source model. Model preprocessing and training equivalence remain the responsibility of the visible native dispatcher cells.

Source-job resume uses a two-phase `running`/`completed` manifest. A matching interrupted job is moved under `OUTPUT_DIR/interrupted_jobs`; a foreign spec or damaged completed artifact fails closed.
