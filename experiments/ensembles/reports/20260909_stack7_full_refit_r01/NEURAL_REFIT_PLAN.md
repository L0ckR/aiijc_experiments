# Five GPU producers: full refit for the validated seven-source stack

Prepared; no GPU fitting or test inference has been launched by this implementation task. Parent owns the registered master/lane configs, jobs, CPU producers, stacking/calibration and final submission.

## Frozen model recipe

Each source recipe must equal its entry in the validated `20260908_nested_seven_producers_r02/gpu_recipes.json`, whose path and hash are separately pinned in the new GPU master. All five train fresh on every8964 labeled training object, seed42, from exact externally pretrained weights; no nested task-trained checkpoint is reused.

- SigLIP SO400m384: pretrained six-view frozen descriptor warm head40BCEepochs, then last4blocks+norm3epochs; B4/accum2, no reflection/TTA, scaler1024.
- DINOv2-base336: same40+3 scheme, B8/accum1, no reflection/TTA, scaler65536.
- ConvNeXt tiny224 /small320 /base320: original complete MultiViewNet trained8epochs; B8/accum1 for tiny, B4/accum2 for small/base; original legacy reflection training and two-way logits TTA. LR/scheduler/weight decay remain the validated values.

**Exact accumulation caveat:**8964 is divisible4 but not8. Sig's last single microbatch uses dynamic divisor1, whereas the validated ConvNeXt-small/base code always divides by accumulation2. This last-window half-gradient is intentionally preserved, not silently changed to the newer sample-count fix. DINO/tiny accumulation1 are unchanged. Checkpoints/report explicitly record `accumulation_policy=validated_r02_microbatch_means`. A targeted test checks this difference at the actual2241microstep horizon.

Operational V2 guards are reused: strict ID/image/geometry inputs, explicit saved precision, finite losses and minimum one successful image optimizer update, final fixed checkpoint, complete provenance. The dormant count-head branch is explicitly unsupported. None changes the normal forward architecture or weight layout.

## IDs, geometry and images

`--config GPU_CONFIG --job JOB`. Master fields: report,model_root,data_root,labels,test_ids,gpu_recipe_file,gpu_recipes_sha256,validated_gpu_recipe_file,validated_gpu_recipe_sha256,input_sha256,precision_contract; optional expected_train_rows8964,expected_test_rows669,gpu_workers2,gpu_cpu_threads2. Job: id,source,fit_ids,predict_ids,fit_ids_sha256,predict_ids_sha256,seed42,output_dir,checkpoint_dir.

Job IDs must exactly match authoritative train/test CSV order and coverage, with unique nonempty disjoint IDs. Train and test geometry tables are assembled separately, required to have identical column order, then joined. Actual preparation inspection found9633×87raw columns and9633×808all-cleaned columns before fit-only cleaning; no scaler/model was fit during this inspection. Cleaner/median/mean/std use8964train only; test rows cannot determine feature retention or normalization. Raw Conv geometry preserves historical inf/NaN→0; all-cleaned geometry uses saved train medians and clip[-10,10]. Train/test PNG indexes are separate strict indexes with no intersecting IDs.

Test input frames contain item_id only. No test labels, calibration, validation scores or epoch selection are available to these GPU producers.

## Outputs and replay

Model checkpoints must resolve under the new external `/mnt/c/.../stack7_full_refit_r01/models` root, with fresh last.pt. Sig/DINO save every trainable delta parameter over the exact pinned pretrained backbone; ConvNeXt saves full state. Saved preprocessing includes columns, medians, means, stds, dropped-feature reasons and training-ID hash, alongside all training/test IDs, fixed budgets, seed, precision and recipe.

Each job outputs predictions.npz (Unicode item_id, float32 probability Nx11), probabilities.csv (item_id +canonical p_OUTPUT columns), fit_report.json with checkpoint/NPZ/CSV/source/config/job/recipe hashes, epoch loss history, time, peak CUDA memory and update/skip counts. Partial failures write failure.json; completed artifacts/checkpoints cannot be overwritten.

`replay_refit_seven_gpu.py --config GPU_CONFIG --job JOB --output FRESH_AUDIT_DIR --limit669 --atol1e-6` restores saved scalers without refitting, loads external+delta or full state strictly, reuses exact inference batch/TTA/precision, and compares all669test probabilities. It hashes pinned sources/inputs and checks full-refit ID coverage and precision. PASS requires exit0 and passed true at rtol0/atol1e-6; no tolerance relaxation. ConvNeXt device transfer uses `.to(device, memory_format=channels_last)`, avoiding the previous `.cuda(memory_format=...)` API error. No GPU replay has run during preparation.

## Preparation checks

Five targeted CPU tests: full-ID/order/seed guards; train-only scaler plus saved-test replay; train/test schema/missing-row rejection; exact validated tail-gradient divisor; nonempty output rejection without modifying existing artifacts. Both CLI help commands and compilation pass. Source files are new: scripts/refit_seven_gpu_producer.py, scripts/replay_refit_seven_gpu.py, tests/test_refit_seven_gpu_producer.py. Their imported V2 helpers, strict input modules, numerical/model dependencies, precision contract, caches, train/test tables and pretrained hashes must be included in parent input pins before launch. No existing nested r02 source/config/checkpoint was edited.

## Actual launch

The authorized sequential queue started with PID1105945, first SigLIP child1105946. GPU_LAUNCH.json pins commands/config/source; gpu_queue_status.json is the live status. All five jobs require complete669-row independent replay before advancing. The fresh SigLIP warm head completed40epochs in53.9s, then image fine-tuning began with finite logged loss. This is execution progress, not completed models or submission. GPU_ETA.json records historical timing estimates (~172minutes summed median scaled fits, plus replay/loading; approximate3–3.5hours).
