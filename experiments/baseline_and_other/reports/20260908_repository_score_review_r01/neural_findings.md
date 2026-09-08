# Neural training/inference review

Scope: src/data.py, model.py, dino_stat_net.py, frozen_view_head.py; train.py, predict.py, finetune_dinov2.py; frozen nested GPU producer and its replay. Read-only review of active recipes; only tiny CPU reproductions and an explicitly authorized versioned replay repair. No GPU, fit, score recomputation, queue operation or frozen-source change by this reviewer.

## P1 — actual ConvNeXt replay crash, fixed in a separate unexecuted revision

**Location:** `scripts/replay_nested_seven_gpu_producer.py:92`.

`model.cuda(memory_format=torch.channels_last)` raises `TypeError: Module.cuda() got an unexpected keyword argument 'memory_format'`. Actual evidence: `experiments/ensembles/reports/20260908_nested_seven_producers_r02/replay_o0_i0_convnext_base.log`. Failure happened after checkpoint loading and before the first ConvNeXt prediction. It says nothing about numerical parity or trained-weight quality; the producer itself correctly uses `.to(device, memory_format=...)` at line188. Supervisor safely paused.

CPU reproduction on an actual torch.nn.Conv2d gives exactly that exception; `.to(device='cpu', memory_format=torch.channels_last)` works and retains a functional forward. My previous replay review missed this API difference; earlier tests covered delta/scaler restoration but not device transfer dispatch.

Authorized repair is **new** `scripts/replay_nested_seven_gpu_producer_r02.py` SHA `2c4a0f1e416ca5f8c574f121b3d188da8bf42f301edb24047117cde52859da40`, using `move_for_inference` and `.to`. Original9d15a787 replay remains unchanged. `tests/test_nested_gpu_replay_device_r02.py` SHA `82ed309f8ec57f41aedaa3cfbfeeba10f0a4b7d2c937a78b1e883dd1ef4cfd0a`: two tests PASS (real CPU channels-last and explicit CUDA dispatch mocked without using GPU). Root owns prereg and rerun; this review does not claim real replay PASS.

## P2 — unequal final microbatch sizes are weighted as equal microbatches

**Locations:** `scripts/nested_seven_gpu_producer.py:224–232`; `scripts/finetune_dinov2.py:147–150`; legacy `scripts/train.py:105–106`.

The criterion returns each microbatch's mean. Dividing by the number of microbatches corrects the short accumulation-window *count*, but does not correct unequal microbatch *sizes*. For B4 followed by finalB1, `(mean4+mean1)/2` gives the last sample weight.5 instead of.2. A CPU linear-loss example with sample gradients `[1,1,1,1,10]` produces5.5 instead of the true sample-mean2.8. This is separate from the already documented legacy ConvNeXt attenuation of an incomplete accumulation window.

Active r02 SigLIP B4/accum2 and ConvNeXt-small/base B4/accum2 can encounter it. First outer0/inner0 fit has2656rows, divisible8, so its completed fits are unaffected. Actual planned fit counts include2677,2693,2661 (remainder5),2622/3974 (remainder6) and2639 (remainder7). DINO and tinyB8/accum1 have no multi-microbatch imbalance. Warm batch64's ordinary smaller final optimizer batch is a different, conventional SGD behavior.

Effect: changed weighting in one final accumulation window per epoch, not label leakage or invalid held metrics; no measured score delta. Future maintenance should weight each microbatch sum by actual samples in its accumulation window and test full-gradient equivalence. Parent explicitly keeps the already fixed training recipes unchanged; do not patch the current run or reinterpret partial-window behavior as a new model improvement.

## P2 — legacy prediction leaves TF32 defaults different from training OOF

**Locations:** `scripts/train.py:25–28`; `scripts/predict.py:57–59`.

Training calls seed_everything, setting CUDA matmul TF32=True and cuDNN TF32=True before OOF inference. Prediction only changes flags if `--disable-tf32` is supplied; otherwise fresh Torch2.14 defaults measured here are matmul=False, cuDNN=True. Thus the default README legacy prediction path does not explicitly reproduce OOF matmul precision. FP32 linear/attention layers may differ enough to cross a threshold; no GPU error magnitude or score consequence was measured here.

This is **not an autocast mismatch**: train.py infer38–45 and predict.py infer31–38 both have no outer autocast and operate on float32 image/geometry inputs. The training optimization loop alone uses autocast. DinoStatNet's encoder autocast is internal and used identically by both its training/inference forwards.

Active nested producer/replayer both call seed_everything and are unaffected. Beststat10 raw recovery scripts explicitly set True/True (`reproduce_stat10_from_raw_r02.py:120`, r03.py:138), so this finding does not invalidate their completed reproduction. Repair should be a declared precision contract recorded with calibration/checkpoints, not a silent global-default change to old outputs. A future legacy replay should quantify raw/binary drift under its actual saved recipe.

## P2 robustness — fixed epochs do not guarantee every optimizer step executed

**Location:** `scripts/nested_seven_gpu_producer.py:233–241`, completion fields272–283.

GradScaler can skip an update despite finite scalar loss; the source records skips but full mode has no minimum-successful-update completion gate. Therefore an extreme all-skipped fit could still emit finite probabilities and status completed. This is a robustness gap, **not observed failure of current completed fits**: metadata show firstSig996successful/0skipped, firstDINO994/2 and firsttiny2654/2. Resource probes had zero skips but cannot guarantee that for later full training. Cosine scheduling advances by epochs, as declared; do not describe the protocol as identical numbers of successful Adam updates.

The supervisor can cheaply flag zero or anomalously high skipped-update ratios from fit_report without altering weights or hyperparameters. Any repair to training failure policy needs a versioned source; no restart or recipe change is recommended for the two rare recorded skips.

## P3 dormant API error — count output is undefined

**Location:** `src/frozen_view_head.py:90–91` references `self.count_head`, but FrozenViewHead.__init__ does not define it. Calling return_count=True raises AttributeError. None of the active nested, legacy train or fine-tune paths request that flag; no effect on current measurements. Remove the stale option or add an explicit supported count-head constructor before using this branch. Do not infer that the current model has a trained count task.

## Checks with no new blocker

- Six-view splitting, default ImageNet normalization and explicit SigLIP.5 normalization match current recipes. Historical background-flipping modes remain explicit; prior augmentation findings are not relabelled as new bugs.
- Nested fitting consumes numeric targets only for fit IDs; prediction dataset is ID-only. Geometry selection/median/mean/std is fit-only. Historical408 label-selected list is not reused.
- Last4+norm are trainable, pretrained pool frozen; backbone.eval during partial fine tuning preserves frozen behavior. Head.train supplies dropout during optimization; infer sets model.eval before probability computation.
- Warm transfer is a fresh fixed40epoch fit followed by explicit RNG reset, no held-selected checkpoint; architecture and geometry width match the saved state. Fixed3/8epoch horizons are intentional and distinct from old validation-selected checkpoints.
- Sig/DINO trainable-delta checkpoint includes head+adapted norm; exact key-set replay over pinned external weights prevents missing adapted parameters. ConvNeXt saves full state. DINO external positional embeddings use official timm resampling, already strict-load checked on CPU.
- No evidence found here of a new label leak or wrong TARGET_COLUMNS permutation. Numerical replay beyond the prepared regression tests remains root's responsibility after the versioned device fix.
