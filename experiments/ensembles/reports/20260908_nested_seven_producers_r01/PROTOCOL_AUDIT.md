# Strict nested historical-seven producer protocol audit

## Required split and fit graph

Use the three immutable original folds as outer held sets. For outer `k`, split only the other two folds with `MultilabelStratifiedKFold(3, shuffle=True, random_state=20260908+k)`: the first validation part is calibration and the remaining rows are development. Then form three inner folds only inside development, with their seed fixed in config before execution.

For every one of the seven named producers and every outer fold, run three development-inner fits plus one development-only fit: `3 outer × 7 sources × (3 inner + 1 dev) = 84`. Inner predictions cover every development ID exactly once and train the meta model. The dev-only producer predicts calibration and outer held without using either set's labels. Calibration labels fit only the final block recipe; outer-held labels are read once after every producer and meta artifact is frozen.

The job manifest has exactly these fields: `id`, `source`, `outer`, nullable `inner`, `role` (`inner` or `dev`), `fit_ids`, `predict_ids`, integer `seed`, `output_dir`, and `checkpoint_dir`. Each prediction artifact must contain unique `item_id`, canonical 11 columns in `TARGET_COLUMNS` order, finite probabilities in `[0,1]`, exact `predict_ids`, producer recipe/source hashes, checkpoint hash, and exact fit/predict ID hashes.

## Seven fixed producer identities

The experiment must use seven explicit new nested producer names corresponding to the historical roles: SigLIP, DINO, current stat geometry, ConvNeXt base, ConvNeXt run A, legacy geometry, and ConvNeXt run B. “Historical” means the recipes are reconstructed and frozen before results; it does not permit loading their supervised OOF/checkpoints. Allowed initialization/input is external pretrained weights, frozen label-free embeddings, or raw geometry. Any head, scaler, feature selector, checkpoint, epoch selector, or calibration previously fitted with challenge labels is forbidden.

Each source recipe must pin architecture, pretrained-weight ID/hash, preprocessing, train augmentation/TTA, feature columns, optimizer, epochs, scheduler, seed derivation, batch/accumulation, loss/class weights, and checkpoint policy. Historical hyperparameters and feature-name lists may be frozen as preregistered design constants; this repeat cannot undo the human development history of those choices. Fitted supervised checkpoints, scalers, encoders, feature-selector states, or thresholds may not be reused. The new checkpoint policy must be a fixed final epoch or a development-inner-only rule; it cannot inspect calibration or outer held. Recipe hashes are part of every job artifact.

The historical `stat_current` list is not a data-independent feature definition. `scripts/experiment_stat_features.py` builds it by greedily accepting `tri`, `local`, `render`, and `ratio` blocks from fold-1 label scores after fitting fold 2, and records the result in `models_stat_v1/selection.json`. A strict producer therefore cannot reuse that selected list. It may either use the preregistered complete raw feature definitions, or rerun the fixed block-selection algorithm using only each job's `fit_ids`. The latter is an additional internal supervised fit: its candidate scores, accepted blocks, selector fit/validation IDs, and selected schema must be saved under that job. It does not increase the top-level count of 84 producer jobs, but the report must count and disclose these internal selector fits.

`cleaned_geometry()` itself applies fixed per-row masking and does not estimate global moments. `FeatureCleaner.fit`, imputation, normalization, duplicate/constant removal, CatBoost fitting, and any supervised block selection must all use only `fit_ids`. No helper may call a globally prepared scaler, median, or selected-column artifact.

## Meta and metric contract

For each outer fold:

- fit per-label same-label logistic regression with `C=.1` on standardized clipped logits from development inner-OOF only;
- evaluate three matched arms: reconstructed three-source baseline, three-source same-label stack, and seven-source same-label stack;
- construct quality input as an all-11 tensor and defect input as a separate ten-column tensor;
- fit `block_calibration_v2` only on calibration rows, then apply once to outer held;
- preserve raw development-inner OOF, calibration, and held predictions for every source and arm, scaler/meta state, recipes, thresholds, IDs, AP/F1 and additive score components.

The three-source baseline must use the same newly nested SigLIP/DINO/stat producers as the three-source stack. It may not substitute the historical stat10 binaries or global OOF. Seven-versus-three is meaningful only when splits, producer budgets, calibration rows, and threshold API are identical.

## Minimum gates before any fit

1. The pure manifest validator reports exactly 7 sources, 84 unique jobs, 63 inner jobs and 21 dev jobs.
2. All outer development/calibration/held sets are pairwise disjoint and cover the intended original outer-train/held rows; all three inner validations partition development exactly once.
3. Every source recipe is immutable and hashed; `feature_selection_scope` is explicitly `none`, `data_independent`, or `fit_only_supervised`. A fit-only supervised selector supplies an internal-fit manifest; no global fitted warm-start/checkpoint/scaler/selector state is referenced. Preregistered data-independent feature definitions and historical hyperparameters are allowed and explicitly recorded as reused development choices.
4. External pretrained weights and frozen label-free caches are ID-complete and label-free; raw geometry extraction is deterministic and version-pinned.
5. Output/checkpoint directories are fresh and unique per job; resume accepts an artifact only after its hashes, IDs, recipe and probability contract pass.
6. Meta evaluation must refuse incomplete source coverage, reordered labels, missing saved states, or any fit-ID intersection with calibration/outer-held IDs.

`protocol_validator.py` and `protocol_contract_tests.py` provide the initial schema/leakage tests. Producer-specific adapters still require focused parity tests against their frozen recipe definitions before the 84-fit launch.

## Interpretation boundary

This is a strict nested repeat of fixed historical producer *roles* on the existing 8,964-row development set. It removes supervised producer leakage into each outer held fold. It does not create a pristine external dataset, erase earlier human exploration of these folds, or guarantee byte identity with heterogeneous historical checkpoints. Report it as nested development evidence; an LB or untouched external test remains separate.
