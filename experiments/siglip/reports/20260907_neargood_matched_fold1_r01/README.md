# Near-good matched fold1: training completed

Both arms use the same frozen source head `models_siglip2_bce_fold1_v1/fold_1.pt`, seed42, original fold1, last4 visual blocks, 384px six views, metric BCE, one executed epoch with three-epoch cosine horizon. The only training intervention is normalized quality-loss weight2 for objects having at most one defect, versus weight1 in control. Training5999 rows; raw held probabilities2965 rows. Source, configuration and helper hashes match preregistration.

Smoke passed finite nonzero backbone update1.0252e-5, peak2,747,871,232bytes. Training durations: control541.4s, near-good540.8s; inference and serialization followed each. Both exited successfully. Same-held threshold-optimized scores14.559426/14.566486 are calibration diagnostics only, not independent gains. Cross-fit evaluation is separate; no epoch selection, test export or leaderboard action here.

Small config/history/OOF artifacts are archived under `control_metadata/` and `neargood_metadata/`. `archive_manifest.json` verifies byte identity to external outputs. Full model weights remain in `/mnt/c/Users/doly2/ai_challenge_experiment_models/20260907_neargood_matched_fold1_r01/` because their combined size exceeds available Linux disk. Actual training paths were not modified during execution.

This original fold has informed historical development; it is not a pristine holdout. The comparison resolves the unequal-epoch control limitation of the earlier fold2 recipe, but does not by itself establish leaderboard improvement.
