# Larger semantic encoder candidate: SigLIP 2 SO400M

## Completed frozen-encoder result

Full train (8964) and test (669) caches completed. The attention+BCE head
completed 40 epochs on original fold 0, seed 42, with statistical features.
Selected epoch 3: same-fold calibrated 14.234943; cross-calibrated 13.798199
(quality F1 0.692880, weighted defects F1 0.686940).
Matched Base cross-calibrated score is 13.994054: delta -0.195855,
paired bootstrap 95% interval [-0.530722, 0.126225].
Evidence: `reports/siglip2_bce_comparison.json` and
`models_siglip2_so400m_bce/history.json`. This frozen-encoder variant does not
improve the reference and does not establish 16+. Validation selected the
checkpoint, so this remains a development estimate, not an independent test.
The launch notes below describe the earlier setup, not current job status.

Primary source:
https://google-research.github.io/big_vision/big_vision/configs/proj/image_text/README_siglip2.html .
The authors describe vision-language pretraining and improved semantic/dense
representations. Hypothesis for this task: semantic features may help abstract,
set and simple labels. No improvement on our mesh data has been established.

CPU loading and forward pass succeeded for
`vit_so400m_patch16_siglip_384.v2_webli`: 428,256,704 parameters, 1152-dimensional
features, 576 spatial tokens at 384px, no CLS token. Pretrained pooling yields
a 1152-dimensional vector. Normalization is mean/std (0.5,0.5,0.5), unlike DINOv2.
Pretrained weights are cached. Full GPU extraction is now running into
`data/siglip2_so400m384`, log `reports/siglip2_extraction.log`; no classifier
training or validation has completed for SigLIP yet.
GPU smoke extraction has since completed on two train and two test objects.
Six-view descriptors have shape (2,6,2304) with finite values. Full extraction
has started after the 4-block DINOv2 fine-tuning run; do not treat this as a measured
classification result.

`extract_dinov2_views.py --backbone ... --size 384` now supports this encoder:
it uses the encoder normalization and pretrained pooling when no CLS exists,
concatenated with mean patch features. The original DINO descriptor path is
unchanged. Two descriptor tests bring the suite to 41 passing tests.
Whole-frame resize intentionally preserves occupancy instead of the model
card's center crop. This is an explicit task-specific preprocessing choice.

## End-to-end experiment

`finetune_dinov2.py` now accepts an explicit `--backbone` and checks that it
matches the source head cache. It uses that cache's normalization and image
size. No-CLS encoders use pretrained pooling plus the mean of all patch tokens;
the DINOv2 default remains unchanged. A regression test covers the no-CLS
descriptor and its gradients; 43 tests pass.

SigLIP2 last-four-block training smoke passed on eight real batches:
62,080,529 trainable parameters, finite nonzero gradients, actual tracked
weight update 1.0252e-5 and 2,792,432,128 bytes peak allocated GPU memory.
Three-epoch training launched in `models_siglip2_finetune`, with the selected
frozen BCE head, original fold 0, seed 42, backbone LR 1e-5 and head LR 5e-5.
Log: `reports/siglip2_finetune_train.log`. This launch is not a quality result;
use the history and subsequent cross-calibrated evaluation when available.

Epoch 1 fine-tuning validation completed: same-fold calibrated 14.382990;
cross-calibrated 14.163815 (quality F1 0.718000, weighted defects F1 0.698381).
Against Base 13.994054, delta +0.169761, paired bootstrap 95%
[-0.159272, 0.460364]. This is encouraging but not a significant or independent
improvement, and remains below 16. Report:
`reports/siglip2_finetune_epoch1_comparison.json`. The candidate prediction
path can be replaced by later epochs; this report captures epoch 1.
Epoch 2 is running. Do not treat this as the completed three-epoch result.

Epoch 2 completed: same-fold calibrated 14.364145, below epoch 1's
14.382990. The selection rule therefore retains the epoch-1 checkpoint and
OOF file. Do not recompute that unchanged file and label it epoch-2 predictions.
Cross-calibrated score of the currently selected model remains 14.163815.
The third epoch is still required to finish this run.

Final run completed all three epochs. Epoch 3 same-fold calibrated score:
14.314834, below epoch 1. Selection retains epoch 1; final cross-calibrated
score is therefore 14.163815, not a new independent improvement. The target
16 has not been reached. Final comparison: `siglip2_finetune_final_comparison.json`.
