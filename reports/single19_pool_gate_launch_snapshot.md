# SigLIP pretrained attention-pool adaptation: launched bounded gate

Running one originalfold1 training epoch, **scheduler horizon remains3epochs**.
Candidate models_research/single19_siglip_pool_fold1; process416205,
session57319. Initial real progress100/5999microsteps in41.8s, finite loss.26347.
Only this new gate was started; existing fine-tunes left running.

The final recipe uses **NO gradient checkpointing**, matching the immutable
metricfold1epoch1 control. Same source frozenhead, source cached encoder,
last4blocks, geometry, metricBCE, seed, LR, batch1/accum8, gradscale1024,
workers2 and no normalflip. Only existing pretrained AttentionPoolLatent
(15,238,352parameters) is additionally trainable. No cold new head, new
backbone, new labels, learning objective or augmentation is introduced.

Opt-ins added to existing code: --unfreeze-pool, --stop-after-epochs,
--gpu-memory-gib. Defaults preserve previous model state keys and predictions.
--epochs3 --stop-after-epochs1 ensures both the plannedscheduler and actual
first-epochLR exactly match control. Inference checkpoint now records the pool
trainability flag; parameter architecture/state names are unchanged.

## Actual validation before full launch

- 4new CPUtests passed: default exactprediction/state identity, correct pooled
  gradients/frozenparams, unsupportedCLS rejection, epoch-budget/scheduler.
- 5existingDinoStatNet tests passed. Parent ran153discoverytests successfully.
- GPU2step noGC smoke from fresh baseline: allocatedpeak3,002,984,960B
  (2.797GiB), reserved3,240,099,840B. All13poolparameter tensors updated
  ~1e-5, includinglatent/q/kv/proj/norm/MLP. **All279frozen backbone parameter
  tensors** verified bitwise unchanged. Frozen snapshots stored onCPU.
- A prior GCsmoke also passed, but full gate does not use GC; no unverified
  compute-setting change is included in the candidate/control comparison.
- Fresh device check before launch:6417MiB free. Parent explicitly authorized
  cap4.5GiB whenfree>5.5GiB. Full job uses that hard allocatorcap because a
  two-step smoke has not measured every later warm-optimizer allocation peak.

## Evaluation/provenance

After successful training exit0, shell automatically runs
compare_single_models.py --fold1 against immutable
reports/single19_metric_fold1_epoch1/oof_image_fold_1.csv. Same exact2965IDs,
cross-calibrated F1 and pairedbootstrap. Candidate uses only epoch1, no
checkpoint/seed sweep. Existing source head/control were historically selected
on development labels; the comparison is not pristine independent validation.

Sourcehead, controlprediction/snapshot and sourcecode SHA256 values are saved
in reports/single19_pool_gate_provenance.json. EncoderHF localrefs/main is
5269a45a3c4b03a8efae511eac9bcacdf4bf55e9; bothHF/Transformers forced offline
by invocation. Smokeweights are not the training initialization.

Current logs: reports/single19_siglip_pool_fold1.log. Future comparison:
reports/single19_siglip_pool_fold1_comparison.json and corresponding.log.
No candidatevalidation score or >19 claim exists at this launch snapshot.
At current concurrentGPU throughput, roughly40min training plus validation is
an estimate, not a promised completion time.
