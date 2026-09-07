# Single-model ConvNeXt Base + statistical feature fusion

Objective: individual models exceeding 16 locally, not another prediction blend.
No score above 16 has been established by this experiment yet.

`scripts/train_stat_fusion.py` warm-starts `models_runB/fold_0.pt` with its exact
original split. It retains the original geometry encoder and adds a 408-input
statistical encoder (LayerNorm -> 256 -> 128). Its output is added to the learned
geometry representation before the shared classification head. The final
linear layer starts at zero, preserving the original eval predictions exactly.
This is a jointly trained feature-fusion network, not an output ensemble.

Statistics are the previously selected triangle/render/geometry features. Their
cleaning, medians and normalization are fitted only on fold-0 training rows;
normalized values are clipped at +/-10. Original geometry preprocessing stays
identical to the source checkpoint. Both branches see the same object.

Schedule: 3 epochs, batch 1, accumulation 8, seed 42. First epoch trains the head
and feature branches while the image backbone is frozen; subsequent epochs
also train the last ConvNeXt stage at LR 2e-6. Other LR: 1e-4 then 3e-5.
BCE and positive-class weighting match the old neural training recipe.
Historical horizontal normal-map reflection is disabled: it also inverted the
white background's red channel. Old checkpoints/reproduction remain unchanged.
Validation uses no TTA. Feature fusion plus this augmentation change is not a
strict single-factor ablation; a matched no-extra-feature training control
would be needed to isolate fusion's effect fully.
The training script now supports `--no-stat-branch` for that matched control.
It has not been launched as a full training run yet; it does not affect the
already running statistical-fusion process.

The cached original Base no-TTA fold-0 predictions score 14.224991 when calibrated
on the same rows, and 13.994054 with within-fold three-way cross-calibration
(seed 2026). `scripts/compare_single_models.py` evaluates new and original
predictions on exactly matched IDs without mixing them. These are development
estimates, not unbiased post-selection generalization scores.

Two real-data smoke stages (8 batches each) completed, including optimizer
updates. Peak torch memory allocated: approximately 0.83 GB, excluding external
GPU allocations. 33 unit tests passed, including initial-output equivalence and
new-branch gradient flow. No validation metric was calculated in the smoke run.

Training log: `reports/base_stat_fusion_train.log`.
Metrics: `models_base_stat_fusion/history.json` when validation completes.
The same validation fold was already used to select the source checkpoint;
per-epoch calibrated scores are development estimates, not independent tests.
Remaining folds and held-out threshold calibration are required before claiming
an overall single-model result. The 16-point goal remains open.

Interim epoch-2 result: same-fold calibrated 14.269774; cross-calibrated
13.979711 versus original Base 13.994054. Delta -0.014343, paired bootstrap
95% interval [-0.198059, +0.179158]. No established gain. Epoch 3 remains in
progress at that observation. The run has now completed: epoch 3 scores
14.247397, so epoch 2 remains the selected checkpoint. No improvement under
cross-calibration was established; no full-data refit or submission promotion.
