# Strict input-contract fixes

Implemented for future/unpinned paths only. Pinned active nested r02 runtime files (`src/paths.py`, `src/data.py`, `src/tabular_pipeline.py`, and related source pins) were not changed.

## R2: duplicate raw file IDs

`src/paths_v2.py:build_file_index_strict(split_dir, suffix)` is a versioned replacement. It produces the legacy `{item_id: Path}` mapping for unique inputs, excludes `*-checkpoint` files, sorts traversal deterministically, and raises on a duplicate stem.

## R4: absent geometry rows

`src/data_v2.py:MultiViewDatasetStrict` retains legacy valid-row cellwise `inf`/`NaN -> 0` handling. Before that imputation it rejects duplicate frame/geometry IDs, duplicate columns, absent requested geometry IDs, missing requested image IDs, and an empty usable feature schema. Therefore a wholly absent geometry row cannot become a plausible zero vector.

## R5: tabular/submission input coverage

`src/input_contracts.py` provides strict authoritative test-ID reading and exact-coverage checks. `scripts/predict_stat_features.py` now checks authoritative test coverage and required checkpoint columns before selecting/reindexing. `scripts/validate_submission.py` independently checks authoritative test IDs and strict PNG coverage. `scripts/predict.py` changes only its dataset import to the strict v2 dataset; TF32 and inference logic remain untouched.

## Validation

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p 'test_input_guards_v2.py' -v
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -p 'test_prediction_outputs.py' -v
PYTHONPATH=. .venv/bin/python scripts/predict.py --help
PYTHONPATH=. .venv/bin/python scripts/predict_stat_features.py --help
PYTHONPATH=. .venv/bin/python scripts/validate_submission.py --help
```

The six new tests cover positive legacy-equivalent geometry output, duplicate raw stems, missing geometry rows, duplicate geometry IDs/columns, authoritative-ID conflict, submission PNG coverage, and missing saved tabular features. Four existing prediction-output tests remain green. No model training, inference, GPU work, or credential access was performed.

## Saved-CatBoost parity

The current strict `predict_stat_features.py` and a `git show HEAD` legacy snapshot were each run on the current 669-row test data with the same saved full-refit CatBoost checkpoints. Their submission CSV files are byte-identical. The no-fit parity audit also constructs the historical `reindex(columns=...)` matrix and the strict guarded `loc[:, columns]` matrix, then evaluates all 11 saved classifiers twice: matrices, raw probabilities, and final binaries are exact (`max_abs_delta=0.0`). See `stat_input_parity.json` and its paired `.npz` tensor.

## Organizer-root test-ID resolution correction

The common resolver now recognizes the repository's organizer root named `AIC_data`: when `--data data/AIC_data` is used, it considers the sibling official `data/test.csv` in addition to any `data/AIC_data/test.csv`, and rejects conflicting lists. Arbitrary custom roots do not inherit a parent `test.csv`. `validate_submission.py` now accepts explicit `--test-ids`; `predict_stat_features.py` defaults to the common resolver rather than overriding it with a repository-specific path. The actual `data/AIC_data` layout resolves 669 IDs successfully. Numeric CatBoost inputs are unchanged, so no new parity inference was needed.
