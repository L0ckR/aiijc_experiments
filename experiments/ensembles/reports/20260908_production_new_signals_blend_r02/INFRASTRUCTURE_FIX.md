# Calibration and inference guard maintenance

This maintenance change does not recalibrate an existing experiment or alter an existing CSV.

## New calibration API

`src/block_calibration_v2.py` provides a usable separate-block API:

- `fit_block_calibration_v2(labels, quality_probabilities, defect_probabilities)`;
- `apply_block_calibration_v2(quality_probabilities, defect_probabilities, recipe)`;
- `recipe_to_json(recipe)` and `recipe_from_json(text)`.

Recipes have an exact schema name, version 2, canonical target list, one quality alpha/rule/threshold block, and ten defect thresholds. Unknown versions, extra/missing fields, changed target order, invalid probability ranges, and nonfinite values fail closed. The implementation uses `optimize_f1_thresholds` from `src/calibration_thresholds.py`, so all-negative labels and float64 boundary cuts are handled without legacy clipping.

Quality and defect inputs remain separate through fit and application. Tests verify that changing the defect source cannot change quality output and changing the quality source cannot change defect output.

For a future evaluation, calibrate both its baseline and candidate with v2 on identical fit/calibration splits, then compare them on the same untouched held rows. Do not apply v2 only to a candidate while retaining legacy baseline thresholds: that would mix calibration treatments. Do not replace a deployed legacy recipe merely because v2 exists. If an export must preserve the current production baseline, retain its exact binary output as the zero arm and describe v2 candidate calibration as a new matched experiment rather than a replay of old baseline math.

## Inference and schema guards

`src/inference_preflight.py` now:

- validates nonempty fold assignments and unique, non-null `item_id` coverage when IDs are present;
- loads every image checkpoint and requires its saved fold and `TARGET_COLUMNS` metadata to match the expected filename/fold;
- validates every file listed by `inference_manifest.json`, including extra documented dependencies, while still requiring every consumed inference component to appear in the manifest;
- requires the consumed `training_config.json`, `folds.csv`, and `catboost_training_config.json` metadata in manifest hash coverage when applicable;
- rejects absolute and parent-traversal manifest paths.

The existing `experiments/ensembles/models/models_runB` image-only bundle passes the strengthened preflight. `src/label_schema.py` now turns an empty CSV into an explicit `ValueError`; its alias, ambiguity, binary-label, ID, ordering, and probability checks continue to pass.

## Verification

- 14 legacy pipeline guard tests passed.
- 5 float64 threshold optimizer tests passed.
- 4 block calibration v2 tests passed.
- Python compilation and `git diff --check` passed for the scoped files.

Current SHA256 values:

- `src/inference_preflight.py`: `0fb8581686a19eec0ce9de97ece1b97ae0a1733b38cfb0e61118f72ba8f12f92`
- `src/label_schema.py`: `5968123dd54e60bc7b19f4f1f03a9ed03f1c678dd7d06f73d587cbe5b21dd1f4`
- `src/calibration_thresholds.py`: `eb27e6d85bc0c47b016affe2a3713d1278bb9df919bba6a904a123fa6cb082ee`
- `src/block_calibration_v2.py`: `d5796d7d9c1ca7d24bdb4297abfb70e9fe5bbaeb449277ab3dff2e20d9ea86f3`
- `tests/test_legacy_pipeline_guards.py`: `b3939f6024333ed9e429adf5be1e6110ac27f5e6647bc678369752d8db9ac794`
- `tests/test_calibration_thresholds.py`: `4b1790c1836e635504b8bc9953e16c92393b8b49123db5bf202f4757dd52704d`
- `tests/test_block_calibration_v2.py`: `e4a9b81c239c35d1c6bd5c20cee6d67a915127e7d0ecc4c25ad0fc9ed57cd9f7`

## Independent reflection/TTA review

The foreground transform operates on uint8 pixels before normalization, preserves the white background, and the deterministic TTA applies the corresponding operation to normalized tensors. The explicit `none` path performs neither train reflection nor test reflection. Training writes the OOF TTA mode into both checkpoints and calibration; ensemble calibration copies the image calibration mode. The focused reflection suites passed (6 protocol tests and 3 transform tests).

The initial review found a material ordering issue in `scripts/predict.py`: checkpoint TTA compatibility was checked inside the per-fold inference loop, so a mismatch in a later checkpoint could be discovered only after earlier folds completed expensive inference. `src/inference_preflight.py` now has a backward-compatible `include_checkpoint_metadata=True` option that returns only the reflection fields extracted during its existing checkpoint scan. `src/inference_contract.py` validates those fields and the complete threshold/quality/ensemble calibration contract before inference. The caller still has to invoke this contract before constructing datasets or models.

The contract retains the legacy fallback only when both new reflection fields are absent. If `normal_flip_mode` is present it requires an explicit valid `oof_tta_mode`; both modes are validated. It also accepts finite thresholds outside `[0,1]`, which is required for the corrected all-negative-label threshold, while rejecting bool/string/nonfinite numbers. Ensemble weights must contain exactly all labels and lie in `[0,1]`.

An orphan CatBoost directory or metadata file without `ensemble.json` now fails unless the caller explicitly selects image-only inference. A clean image-only bundle keeps its prior default. The new contract tests passed 4/4, the expanded legacy guards passed 16/16, and the historical `models_runB` bundle passed both the old three-value and optional four-value preflight return contracts.

Additional SHA256 values:

- `src/inference_contract.py`: `77e946689a11db60f845aab4f8fbfffaba670b35270481ce59f0a5152fb4cbbd`
- `tests/test_inference_contract.py`: `870805af21ef11523e55ced54065f79bb7a10f41471983676fabfa1463eb4755`
