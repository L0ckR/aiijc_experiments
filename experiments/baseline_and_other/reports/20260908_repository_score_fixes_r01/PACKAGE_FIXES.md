# R8 explicit historical solution packaging

`scripts/package_solution.py` now inventories the **historical FP32 ConvNeXt four-source ensemble** consumed by `scripts/reproduce_final.py`; it is explicitly not beststat10. No real archive was built.

Required canonical payload:9 image checkpoints across `experiments/baseline_and_other/models/{models,models_runA}` and `experiments/ensembles/models/models_runB`;33 per-label CatBoost checkpoints under canonical base/catboost; each image calibration; base ensemble.json/catboost.json; authoritative fold metadata;4 exact FP32 raw-probability CSVs, recipe and reference submission; train/test IDs, train/test_features; source Python files, requirements and README. Source families cannot silently be empty. Fold sets must be proven by folds.csv and any existing training configurations, must agree, and must equal the historical threefold set. Missing/extra image folds, CatBoost folds or per-label CBMs fail closed. Old absent training_config files are not invented or required unconditionally.

Actual test IDs live at `data/test.csv`; the manifest includes those bytes at both data/test.csv and the explicitly mapped organizer-relative data/AIC_data/test.csv. Conflicting existing versions fail. Model files remain at canonical experiment paths; no removed root model aliases are recreated. Symlink sources are read and stored as regular file bytes, with source/archive mapping and SHA256 in the manifest. Before archive writing every source hash/size is rechecked; no existing output archive is overwritten.

## Actual verification

- `python -m unittest discover -s tests -p test_package_solution.py -v`:2 tests PASS, covering synthetic valid archive/hash manifest, regular materialization of symlink weight bytes, canonical names/no root model aliases, and7 missing/conflicting/unexpected inventory cases.
- Real `--dry-run --manifest-out experiments/baseline_and_other/reports/20260908_repository_score_fixes_r01/package_manifest.json`:579 files, exactly9.pt+33.cbm,2,081,072,811 payload bytes at inventory time. No tar or model copies produced; manifest pins the inventory snapshot, not a guarantee that unrelated future source edits retain those hashes.
- Isolated temporary-directory `scripts/reproduce_final.py --cached`:669 rows, exact reference CSV SHA `c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122`. Only required source and small cached CSVs copied; no weights/GPU/raw image inference. Evidence `package_cached_replay.json`; this verifies packaged cache/export closure, not raw checkpoint inference.

Full archive, if later authorized, can use `--out /mnt/c/.../ai_challenge_solution.tar` to avoid the constrained Linux volume. `--dry-run` never creates a tar. Raw organizer PNG/NPZ remain separately supplied; the manifest states this explicitly. Existing executed numerical producers/configs/weights were not changed. Parent owns README, registry, precision and inference-preflight integration.

## Final R8 content-validation correction

Presence checks now include actual CSV and JSON contents. Authoritative data/test.csv must have exactly the item_id schema and unique nonempty IDs; expected row count comes from that file (669 here), not a hard-coded constant. All four probability CSVs must have exactly item_id plus the11 canonical p_OUTPUT columns, unique equal ID coverage, finite[0,1] values and no ragged rows. Arbitrary row ordering is accepted because the actual reproducer sorts and aligns by item_id. Submission requires the exact plain-label schema, equal ID coverage and literal0/1 cells. Duplicate/malformed test IDs fail too.

The frozen four-source recipe requires11×4 finite[0,1] weights summing to1 within1e-6; exact11 canonical thresholds, finite[0,1] alpha, and supported max/product rule. Each image calibration and base ensemble calibration are validated; base image_weights require all11 labels and finite[0,1] values.

Final unit suite: **4 tests PASS**, including10 additional malformed-content cases and shuffled-positive coverage. Real dry-run after code update:580files,2,081,088,416bytes,9PT+33CBM,669 validated test rows; no tar. Separate isolated actual cached replay with **all four probability CSV row orders reversed** again produced the exact reference CSV, SHA c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122. Evidence package_shuffled_cached_replay.json. This is still cached CPU export validation, not GPU inference or training. Manifest is a snapshot and should be regenerated if parent documentation/sources change before final packaging.
