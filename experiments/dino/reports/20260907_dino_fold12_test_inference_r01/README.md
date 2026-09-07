# New DINO folds1/2: verified test inference

**Completed inference, GO artifact contract.** Two existing fine-tuned DINO checkpoints generate separate669×11 raw probabilities. `probabilities_mean_fold12.csv` is their arithmetic mean; no new training, calibration, threshold selection or SigLIP change.

Checkpoint sources: `experiments/dino/models/20260907_dino_full_oof_fold{1,2}_s42_r01/finetune/fold_{1,2}.pt`. Model instantiated with pretrained=False and strict full state loading, so no pretrained download or new initialization affects inference. Saved geometry columns/median/mean/std, raw336six-view cache_transform, batch1, noTTA, original autocast/TF32 policy reproduce the fine-tuner. Test geometry uses saved fold-specific training scaler.

Before each test pass, eight deterministic evenly spaced own-held IDs were inferred and compared with that checkpoint's saved OOF probabilities. Maximum absolute errors: fold1 **2.29332e-8**, fold2 **2.92809e-8**, below fixed1e-4gate. IDs and individual records are in held_preflight/results. No held-label calibration was performed.

Both fold CSVs and the mean contain exactly669 unique test IDs in `data/test.csv` order, canonical `p_OUTPUT:`11targets, finite[0,1]. Independent CSV audit checks mean agreement within serialization precision (<1e-7). Two synthetic saved-scaler tests passed. All source/checkpoint/config/output hashes retained in results/manifest.

Actual runtime31.33s on RTX4070TiSUPER. Initial WSL snapshot showed desktop/non-Linux GPU utilization; root confirmed no active competing ML GPU jobs and authorized batch1 if>8GiBfree. Runtime checked free memory before loading, limited allocator to50%, and touched no other process. Ownheld and fulltest inference completed successfully.

Root and Sol own downstream oldSigLIP/newDINO ablations. These verified probabilities alone establish no classification or leaderboard gain. The old full-refit SigLIP output remains unchanged. Run command/config, execution snapshot and output hashes preserve reproducibility; do not rerun into this completed directory.
