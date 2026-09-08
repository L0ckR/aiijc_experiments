# Five GPU producers: fixed recipes for strict nested validation

Prepared; no dataset training or GPU resource measurement has run under this ID. The parent owns the master split plan and registration. These are new fixed-horizon recipes preserving the five historical model families, **not an exact replay of historical checkpoint selection**.

| Source | Actual historical architecture evidence | Fixed new recipe |
|---|---|---|
| siglip_current | `experiments/siglip/models/20260907_siglip_full_oof_fold2_s42_r01/{head,finetune}/config.json` | SigLIP SO400m384, six attention-pool+patch-mean2304 descriptors; FrozenViewHead40 BCE epochs, then last4 blocks+final norm3 epochs. Backbone1e-5/head5e-5, AdamW.01, cosine3; B1 accumulation8; scaler1024; no reflection/TTA. |
| dino_current | `experiments/dino/models/20260907_dino_full_oof_fold1_s42_r01/{head,finetune}/config.json` | DINOv2-base336, CLS+mean patch1536; same40+3 architecture/optimizer, scaler65536; no reflection/TTA. |
| convnext_base | `experiments/baseline_and_other/models/models/fold_0.pt`: backbone/image_size/features | ConvNeXt-tiny fb_in22k_ft_in1k224, original MultiViewNet, all layers trainable,8epochs, B4 accumulation2. |
| convnext_run_a | `experiments/baseline_and_other/models/models_runA/fold_0.pt` | ConvNeXt-small fb_in22k_ft_in1k320, original MultiViewNet, all layers trainable,8epochs, B1 accumulation8. |
| convnext_run_b | `experiments/ensembles/models/models_runB/fold_0.pt` | ConvNeXt-base fb_in22k320, original MultiViewNet, all layers trainable,8epochs, B1 accumulation8. |

ConvNeXt checkpoint metadata prove architecture, resolution,87 geometry names, targets and seed42. Their old folders lack training_config; runB/train.log is empty. They **do not prove old epoch horizons, learning rates or microbatch sizes**. We fix8epochs and head LR3e-4/backbone6e-5, AdamW weight_decay2e-4, cosine8 from source `scripts/train.py`; memory-bounded microbatch sizes are declared above rather than invented as historical facts. All ConvNeXt use historical whole-background normal reflection during training and two-way reflection logits TTA. Their87 raw feature inputs preserve the historical inf/NaN→0 rule, with mean/std fitted only on job.fit_ids.

The partial-ViT warm stage uses40epochs, batch64, LR5e-4, AdamW.01, cosine40; attention head dropout.35. All heads use sqrt inverse-prevalence BCE pos_weight clipped[.75,6], fitted on job.fit_ids, and equal target weights. Fine tuning resets RNG, matching the historical separate process. Pooling weights stay frozen. Historical SigLIP fold0 had scaler65536, whereas folds1/2 used1024; this new protocol fixes1024 for every SigLIP job before any held evaluation. No near-good or ranking loss.

## Removed selection leakage

Historical `models_stat_v1/selection.json` was **label-selected**: `scripts/experiment_stat_features.py` lines99–140 greedily accepted feature groups using fold1 scores. That408-column selection is NOT reused. New SigLIP/DINO geometry uses all label-free `assemble` columns and historical `cleaned_geometry` availability mask. Constant/duplicate FeatureCleaner, median, mean and std are fit only on fit_ids; clipping[-10,10] is fixed. This may change head input dimensionality and prediction quality; it is necessary for the requested nested exclusion guarantee. The five trained image architectures are retained, not replaced by a frozen-feature or linear probe.

Only externally pretrained initialization is loaded. Immutable cached frozen image descriptors are used solely for the fresh fit-only40epoch warm head. Their configuration, IDs and tensor bytes are pinned in gpu_recipes.json. No task-trained historical state is loaded. All checkpoints are the final fixed epoch; prediction frames contain item_id only and no targets. Numeric target arrays include fit IDs only. No calibration or score is computed by this producer.

## Reproducibility and storage

`gpu_recipes.json` records exact local external safetensors paths, SHA256 and HF snapshot revision for every backbone; all five are cached, no network or download required. `source_hashes` pins runner, imported numerical/model code, raw tables and frozen descriptor caches. The parent master uses `gpu_recipe_file`; the job is checked against `src/nested_seven_contract.py` and exact canonical ID hashes. Outputs use Unicode IDs and canonical TARGET_COLUMNS.

Partial-ViT checkpoints save the trainable last4+norm+head delta with the pinned external source recipe; ConvNeXt checkpoints save full task model state. All save paths must resolve under `/mnt/c/`; no task weights are duplicated on the constrained Linux volume. Models preserve scaler arrays/columns/dropped features and complete fit IDs. fit_report includes hashes of job/master/recipes/source/checkpoint/predictions, actual time/peak CUDA memory and fixed budgets.

## Resource measurement before queue

Command template (substitute the parent's registered master/job paths):

```bash
.venv/bin/python -u scripts/nested_seven_gpu_producer.py --config MASTER.json --job JOB.json --resource-probe
```

Resource mode validates the full planned job, then uses only its first16fit IDs: one fresh warm epoch where applicable, at most4 actual image training microsteps including an optimizer update, and inference on those same training IDs. It saves only resource_report.json, no score, probability package or model checkpoint. A separate resource job output directory is required; resource and final outputs cannot overwrite one another. Measurement reports all step times so cold and optimizer-step costs remain visible. Full mode drops the flag and runs the fixed recipe.

Planning estimate, **not measurement**:60 GPU fits across the nested plan are an hours-to-day workload (roughly12–30 GPU-hours depending on320 ConvNeXt and actual dev sizes), plus24 CPU fits. The recent tiny224 reflection run is the closest local cost anchor, but does not benchmark small/base320. Resource measurements must determine feasibility before launching the entire queue; no unreported epoch truncation is permitted.

## Executed lightweight preparation checks

All five external pretrained checkpoints loaded strictly on CPU into their actual architecture. DINO's native518px positional embeddings require the official timm `checkpoint_filter_fn` resampling to336px; the runner uses that same external-pretrained loading transformation before strict load. The initial direct-load check exposed this shape mismatch and was corrected before any GPU job. No task weights or labels were used in the strict-loading test. `pretrained_cpu_preflight.json` records the five successes; parameter counts there use a synthetic3-channel geometry head only to check external encoder compatibility.

Four targeted CPU tests passed: disjoint fit/predict IDs and common hash; ignored invalid held targets; historical raw zero imputation with fit-only scaling; full-geometry constant/duplicate cleaning and scaling ignoring held variability. Test entrypoint: `.venv/bin/python -m unittest discover -s tests -p test_nested_seven_gpu_producer.py -v`. CLI `--help` and Python compilation passed. Resource report separately records successful versus GradScaler-skipped optimizer steps; `finite_update_pass` must be true to claim a real finite training update.
