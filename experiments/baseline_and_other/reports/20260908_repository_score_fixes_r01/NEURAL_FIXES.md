# Versioned neural training maintenance

Implemented only in new modules/entrypoints; no GPU, real producer training or current queue changes. `neural_immutable_audit.json` verifies eight protected numerical/model sources remain byte-identical to the running r02 campaign pins.

## New implementation

- `src/training_contracts.py`: actual sample counts determine each microbatch mean-loss weight, `n_micro / sum(n_in_accumulation_window)`. Handles full, incomplete, unequal and single-microbatch windows. `OptimizerUpdateAudit` counts GradScaler successes/skips and raises when fewer than one successful update occurred. The gate runs before validation/prediction/checkpoint emission; it does not claim every planned step succeeded.
- `src/frozen_view_head_v2.py`: ordinary head output and parameter schema unchanged; `return_count=True` now fails explicitly with a message that no trained count head exists, instead of dereferencing an undefined attribute. No count task or loss is invented.
- `src/dino_stat_net_v2.py`: same external encoder/partial-unfreeze architecture, using the supported V2 head API.
- `scripts/train_v2.py`, `scripts/finetune_dinov2_v2.py`, `scripts/nested_seven_gpu_producer_v2.py`: shared sample-count accumulation and successful-update guard; strict `src.data_v2.MultiViewDatasetStrict` and `src.paths_v2.build_file_index_strict`; explicit training precision via the parent's `src.precision_contract` API. Checkpoints, training metadata and available OOF calibration metadata record `precision_contract` and training_contract_version2. Legacy-style entrypoints retain their declared validation-selected checkpoint semantics; nested V2 retains fixed last epochs/no held target access.

Nested V2 requires a **new master with training_contract_version=2** and explicit source pins for every new numerical dependency. It cannot be substituted into the currently registered r02 master. Batch/window changes alter weights; old models/predictions stay historical, and future quantitative comparisons require a new experiment. Default output destinations for the two legacy-style V2 entrypoints are new canonical directories rather than old model aliases.

## Verification

`python -m unittest discover -s tests -p test_training_contracts.py -v`: **3 tests PASS**. The gradient test checks BCE gradients against a full sample-mean reference for `(rows,batch,accumulation)` cases `(5,4,2)`, `(8,4,2)`, `(9,4,2)`, `(1,4,2)`, `(7,4,3)`, `(11,3,2)` in float64, tolerance1e-12. Other tests reject all-skipped updates and accept stable/growing GradScaler updates, and verify bit-identical ordinary V2 head output plus explicit unsupported-count rejection.

All new files compile. CLI import/help validation depends on the parent-owned precision_contract module being finalized; initial attempts correctly failed while that file was not yet created. No fake module or temporary production fallback was introduced. Final CLI result will be appended after the real module exists.

## Boundaries

No change to current `nested_seven_gpu_producer.py`, `frozen_view_head.py`, `data.py`, `paths.py`, `train.py`, `finetune_dinov2.py`, existing checkpoints, predictions or source histories. No claim of a score gain. The minimum-success guard prevents an all-skipped fit from being accepted; rare skips remain visible and do not automatically trigger hyperparameter changes. Parent owns precision-contract and legacy prediction wiring; Terra owns strict input modules. No central registry/ANALYSIS/README edits here.

Final integration: actual parent precision_contract module is now present. All three `--help` commands completed successfully; the three CPU tests passed again. `neural_verification.json` pins the final new source bytes and records the completed CLI/test checks. No GPU or dataset training was invoked.
