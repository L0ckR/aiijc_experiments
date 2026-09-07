# Next single-model candidate: frozen DINOv2 representations

Primary source: https://github.com/facebookresearch/dinov2 . Authors provide
pretrained self-supervised visual encoders and frozen-feature classification
evaluation. This motivates a different representation from ImageNet-supervised
ConvNeXt; no accuracy claim on our dataset follows from their benchmarks.

Successfully loaded `vit_base_patch14_dinov2.lvd142m` with timm: 85,970,688
parameters, output dimension 768. Public pretrained weights are cached locally.
CPU forward pass at 336x336 succeeds. This adapts resolution from the model
card's 518x518 default, to be treated as an experimental tradeoff.

`scripts/extract_dinov2_views.py` uses whole-frame bicubic resize, ImageNet
normalization, CLS plus mean patch descriptors and preserves all six views.
It never reads target labels or fine-tunes weights. Real-data smoke extraction
completed on two train and two test objects. Descriptor shape: (2,6,1536),
all finite. Full extraction has now been launched with batch size 1 and two
workers, alongside the live Base experiment. Its log is
`reports/dinov2_extraction.log`; completion requires `train_complete.json` and
`test_complete.json`, not merely the existence of the allocated NPY files.

Next evaluation must train a single head with train-fitted geometric feature
normalization on the original folds. Frozen features can be cached label-free;
normalization, classifier fitting and threshold calibration cannot use held-out
labels. A successful probe or completed extraction is not a validation result.

`scripts/train_frozen_views.py` and `src/frozen_view_head.py` now implement the
classifier: per-view projection, class-specific attention, geometry embedding,
and a shared head. `--loss bce` is a uniform-label BCE control; `--loss metric`
assigns half the loss weight to quality and half to support-weighted defects.
These are loss proxies, not direct optimization guarantees for F1. Training
refuses partial/smoke caches and fits geometry preprocessing on training rows.
The frozen backbone and learned head form one model, not a blend of separately
trained model predictions. Three head/weight tests bring the suite to 37 passes.
Full extraction completed: 8964 training and 669 test objects, each with six
1536-dimensional descriptors. Two 40-epoch head runs have now been launched:
`models_dinov2_stat_metric` and `models_dinov2_stat_bce`, identical seed 42,
fold 0, features and architecture, differing only in label-loss weighting.
Both head runs completed all 40 epochs. Best checkpoint was epoch 3 in each;
later training losses decreased without improved validation, consistent with
overfitting of the head on frozen representations.

| Loss | Best same-fold calibrated score | Cross-calibrated score |
| --- | ---: | ---: |
| Support/quality weighted | 13.925853 | 13.702114 |
| Uniform BCE | 13.960618 | 13.717273 |
| Original ConvNeXt Base, no TTA | 14.224991 | 13.994054 |

Neither DINOv2 frozen-head variant exceeds Base or the target of 16. The quality
weighting proxy was not beneficial in this paired comparison. Comparisons and
per-class F1 are saved in `reports/dinov2_stat_*_comparison.json`.
The next justified experiment is image-backbone fine-tuning from the epoch-3
BCE head, not more frozen-head epochs or promotion to the final submission.
