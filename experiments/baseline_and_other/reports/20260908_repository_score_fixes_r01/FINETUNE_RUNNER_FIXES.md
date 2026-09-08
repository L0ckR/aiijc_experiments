# DINO fine-tune v2 runner fixes

`scripts/finetune_dinov2_v2.py` had not been used for a production run, so its contract was corrected in place without changing an executed artifact.

- The saved checkpoint and canonical OOF file now always come from the fixed final executed epoch. Earlier validation metrics remain diagnostic and cannot select the same-fold OOF checkpoint.
- Calibration diagnostics use the float64 v2 workflow and save `threshold_optimizer=float64_v2`.
- Checkpoints explicitly record the actual seed, train-only reflection mode, and `oof_tta_mode=image_tta_mode=none`; inherited source-head fields cannot silently claim a different inference recipe.
- Any existing output directory fails before config or checkpoint writes, including an incomplete directory with an old checkpoint.
- Validation inference and calibration run once, after the fixed final epoch. No intermediate epoch score or OOF file is emitted for manual checkpoint selection.
- The checkpoint calls its output `development_fold_requires_source_head_lineage`, marks the metric as same-fold tuned calibration, and stores `source_head_lineage_validated=false`.

The versioned nested GPU producer also rejects zero/invalid epoch, batch, accumulation, warmup, reflection, and TTA recipes before training. It applies every declared non-`none` TTA mode, including foreground reflection, and requires a successful optimizer update immediately before inference and checkpoint creation.

The source head is task-trained. These changes do not retroactively prove that an arbitrary supplied head is independent of the validation fold. A run may be called OOF only when the source-head lineage separately proves that the held fold was excluded from fitting and checkpoint selection; otherwise it is a same-fold development diagnostic.
