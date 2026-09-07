# Normal-structure head: completed outcome

**Rejected for promotion.** Four fixed8-epoch CPU runs completed. All66 normal features versus same-width zero66 control, existing408 geometry and frozen SigLIP6views. Full preregistered design and occupancy-confound caveat are retained in PREREGISTRATION.md.

|Seed|Control score|Normal score|Delta|Conditional bootstrap95%|
|---|---:|---:|---:|---|
|42|13.806672743|13.828104530|+.021431787|[−.122265,.189308]|
|43|13.958459060|13.851011894|−.107447166|[−.268297,.032419]|

Both intervals include zero; observed gain does not reproduce across seeds. The unchanged recipe has no demonstrated aggregate improvement. Do not interpret this as proof normal structure can never help.

Independent audit reconstructed all4 scores from confusion counts; all12 cal-only alpha/rule/threshold optimizations and held prediction replays match exactly. All4 checkpoints have exact5961 fold1/2 fitting IDs and reconstructed fit-only raw median/combined mean/std. Held IDs and all11 labels exactly match3003 fold0 rows. Completed cache PASS/hash matches configured audited_extra_sha256. Normal cache has per-object fields, with no invented NN/reference metadata. Float32 conversion before scaling exactly matches runner. Runner snapshot matches execution SHA.

Per-label weighted score deltas for seed42/43: quality +.078898/−.101013, noisy −.010569/−.009790, simple −.005254/−.011028, lowpoly −.009108/−.003526. Exact all11 contributions and FP/FN are in per_label_comparison.json. No retrospective label selection follows these observations.

Calibration is disjoint cal/held inside originalfold0, with each query held once per seed. Gradient/scaler fit excludes fold0. Prior global feature selection and repeated development reuse prevent pristine holdout interpretation. Existing occupancy controls do not prove normal features are independent of foreground area. Bootstrap intervals were not rerun by this independent audit.

Run `.venv/bin/python experiments/siglip/reports/20260907_normal_structure_head_r01/audit.py` from repo root for audit only. No new training/inference ran during finalization. Primary results, checkpoints, probabilities, audit, execution snapshot and manifest are preserved. Central docs remain root-owned.
