# Independent model-audit preparation

Prepared before the frozen5890 model producer ran. No production audit or target read is claimed. The independent config intentionally has a null producer-config SHA gate; root must pin the final config after native cache completion and before producer launch/audit execution.

The auditor requires the exact five-file terminal output and validates `prediction_complete_before_labels.json` plus all three pre-label artifact hashes before any target-column read. It pins the final producer config/source/all inputs, reconstructs the canonical 5890 complement, checks checkpoint/preprocessing/recipe lineage, applies saved preprocessing without fitting, and runs deterministic CPU replay with threads 4, inter-op 1, and batch 64. All six first64 old-calibration and all5890 raw tensors, plus binaries from the original six recipes, must match exactly.

Only after those gates does it independently compute the official NumPy 11-label F1/support-weighted score, raw and reconciled AP checks, and 2000-replicate paired bootstrap distributions for mean-zero, local-zero, and local-mean at both seeds. It reuses the intended producer normalization helper and makes no claim of an independently implemented normalizer.

Root reviewed actual apply_block_calibration_v2 return dtype int8 (not bool); corrected unexecuted auditor and added actual-int8/invalidvalue checks. All4 testsPASS. Final audit SHA `9e2bc8c1038a771e8b5ac80d0720f66dfd15e2a5fa6d9e94684feaa7836597eb`; final configSHA `6e70cb15b288187ad890284f37ec1f6ba3071fe8e65f8e2cd7e38024f2be81a8`. Producer unchanged.
