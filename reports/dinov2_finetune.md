# DINOv2 image fine-tuning experiment

The frozen-head experiment peaked at epoch 3 (13.960618 with same-fold
calibration, 13.717273 cross-calibrated). Continuing its head training alone
did not help. This run starts from that BCE head and updates the image encoder.

- Single network: DINOv2 ViT-B/14, six 336px renders, CLS+mean patch features,
  class-specific view attention, statistical geometry and a shared head.
- Warm start: `models_dinov2_stat_bce/fold_0.pt`, original fold 0 throughout.
- Trainable: final 4 transformer blocks + normalization + head, 29,281,233 parameters.
- 3 epochs, batch 1, accumulation 8, seed 42, no reflection/TTA.
- AdamW, backbone LR 1e-5, head LR 5e-5, weight decay .01, cosine schedule.
- Retains source-head training-only geometry medians/normalization and BCE
  positive weights. No validation objects enter gradient updates.
- Descriptor precision and whole-frame bicubic preprocessing follow the cached
  frozen-head setup. The head computes in FP32; backbone uses CUDA autocast.

Real-data smoke run: eight batches, finite nonzero backbone gradients, actual
maximum tracked weight change 1.04904e-5, peak allocated GPU memory 1.036 GB.
39 tests passed, including freeze-boundary and end-to-end gradient tests.

The 4-block run completed all three epochs. Log:
`reports/dinov2_finetune_train.log`; metrics: `models_dinov2_finetune/history.json`
after each completed validation. Validation already selected the warm-start
head; epoch-calibrated scores are development estimates, not independent tests.
No result above 16 is established.

Selected epoch 3: 14.250477 same-fold calibrated and 14.081487 cross-calibrated.
The latter is only +0.087433 over the original Base no-TTA comparison.

A matched 12-block run has started in `models_dinov2_allblocks`, log
`reports/dinov2_allblocks_train.log`. Same source head, fold, seed, loss,
learning rates and three-epoch schedule. All transformer blocks, final norm
and head train; patch/position embeddings stay frozen. Real-data smoke:
85,996,497 trainable parameters, finite nonzero backbone gradients, tracked
parameter update 1.04904e-5, peak allocated GPU memory 2.245 GB.
The new launch is not a validation result; its history file is authoritative.

12-block epoch 2 evaluated: same-fold calibrated 14.195983 and
cross-calibrated 13.983090. Compared with Base 13.994054, delta -0.010964,
paired bootstrap 95% [-0.345415, 0.225490]. No improvement is established.
Report: `reports/dinov2_allblocks_epoch2_comparison.json`; it captures the
epoch-2 prediction state, while the candidate path may later be updated by
epoch 3. The third epoch is running; this is not the final run result.

## Completed 12-block run

All three epochs completed; process 252295 is terminal. Selected epoch 3:
same-fold calibrated 14.293259, cross-calibrated **13.954739**.
Quality F1 0.703863, weighted defects F1 0.691611.
Against Base 13.994054, delta -0.039315, paired bootstrap 95%
[-0.324664, 0.246786]. The 4-block final cross-calibrated estimate was
14.081487. More trainable blocks did not establish an improvement.
Authoritative report: `reports/dinov2_allblocks_final_comparison.json`.
Earlier running-state notes above are historical. No result above 16 exists.
