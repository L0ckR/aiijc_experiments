# Prespecified resolution comparison: DINOv2 336 vs 518

The pretrained configuration reports input size 518x518; organizer views are
512x512. The 336 experiment reduces image detail. This experiment changes only
the encoder's input resolution to test whether frozen representations lose
useful fine surface information at 336. It does not establish an accuracy gain
until the same-fold classifier comparison is completed.

The two-object train/two-object test smoke extraction at 518 completed without
errors. Full extraction completed into `data/dinov2_b518`, log
`reports/dinov2_b518_extraction.log`. Existing 336 features remain unchanged.

Completed matched classifier: `scripts/train_frozen_views.py --cache data/dinov2_b518
--loss bce --output models_dinov2_b518_bce`, default fold 0, seed 42, 40 epochs,
same architecture, optimizer, geometry and preprocessing fitted on train only.
Compare against `models_dinov2_stat_bce` using `compare_single_models.py`.
All 40 epochs completed; selected epoch 3. Same-fold calibrated score 14.087544
versus 13.960618 at 336. Cross-calibrated 13.881448 versus 13.717273, delta
+0.164175. This is useful but far below 16; reports/dinov2_resolution_comparison.json.

Lower-capacity linear-head controls also completed, same inputs/split/BCE and
40 epochs: best 13.938521 at 336 (epoch 6) and 14.064062 at 518 (epoch 7).
Neither beats the corresponding attention head on the selection score.

Fine-tuning now derives image size from its source head's cache config, avoiding
an accidental 336px run for a future 518px head. The already running 336px
fine-tuning process is unchanged.
