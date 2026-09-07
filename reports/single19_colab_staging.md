# Isolated Colab SigLIP augmentation experiment

Session `single19-aug`, root `/content/single19_aug`, detached worker PID1448. Upload completed; all local hashes and split checks passed. Remote completion and model quality are not yet established.

Recipe: existing fold0 frozen head `models_siglip2_so400m_bce/fold_0.pt`; pinned SigLIP config; metric-weighted loss; train-only foreground normal reflection; last4blocks;3epochs;batch1;accumulation8;gradscale1024;workers2. Local metric-only comparator is `models_siglip2_metric_finetune_v1` (same settings except workers4, execution GPU, and augmentation). Those execution differences limit exact causal attribution.

Only folds1+2 (5961 rows) train; fold0 (3003 rows) provides development evaluation. The existing fine-tuner selects checkpoint and thresholds on fold0; downstream cross-calibrated comparison must be reported, and this is not independent validation. Raw geometry uses the source fold-head scaler. Full-refit trained models and all-row-fitted geometry are excluded.

Bundle `outputs/single19_colab_aug/bundle.tar.gz`:61,103,479bytes,15chunks; SHA256:a435795bfa82011f2d2f2949b45ac7ca35c7c0cbe1a4a4e974e9836134683730. Per-file hashes stored in bundle_manifest.json. Ranged downloader retrieves only8964 training PNGs (3,460,641,559bytes), checking every SHA256. No test assets are needed. No full frozen feature cache or large pretrained checkpoint was uploaded.

Runner stages: verify files, install dependencies, download PNGs, create isolated train image link, gradient smoke2steps per epoch, fresh full training. Every failure writes explicit stage/exitcode; complete marker requires OOF/model/history. Never interpret an existing PID file as liveness without checking the live process.

Useful commands:

- `colab exec -s single19-aug -f scripts/single19_colab_probe.py --timeout 60`.
- `.venv/bin/python scripts/single19_colab_collect.py` once complete; downloads OOF/history/config/log/markers with hash checks; retains VM and checkpoint.
- `.venv/bin/python scripts/single19_colab_validate.py` verifies staged local bundle.

The large final checkpoint should be transferred in bounded chunks after training, before any VM termination. No termination is scheduled.
