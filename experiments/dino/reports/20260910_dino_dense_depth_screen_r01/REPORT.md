# Dense DINO block-depth screen

All four fixed fits completed. Dense all12 improves defect-F1 in both seeds, but loses overall score because quality-F1 decreases. Preserve partial/scale evidence and all checkpoints; do not promote whole-model replacement from this screen.

| Arm | Score | Quality F1 | Weighted defect F1 | Raw quality AP | Reload maxabs |
|---|---:|---:|---:|---:|---:|
| depth4_seed42 | 13.004630 | 0.668639 | 0.631824 | 0.708161 | 0.0 |
| depth12_seed42 | 12.900769 | 0.642384 | 0.647693 | 0.705110 | 0.0 |
| depth4_seed43 | 12.961685 | 0.674772 | 0.621396 | 0.700796 | 0.0 |
| depth12_seed43 | 12.766534 | 0.641115 | 0.635538 | 0.715415 | 0.0 |

| Label | ΔAP seed42 | ΔAP seed43 | ΔF1 seed42 | ΔF1 seed43 |
|---|---:|---:|---:|---:|
| OUTPUT:abstract | -0.001930 | +0.016280 | +0.059208 | -0.012271 |
| OUTPUT:artifacts | +0.000149 | +0.013472 | -0.035897 | +0.012372 |
| OUTPUT:intersection | +0.004805 | -0.009126 | +0.080808 | +0.000000 |
| OUTPUT:lowpoly | +0.007469 | +0.017098 | -0.007869 | +0.016467 |
| OUTPUT:noisy | +0.001507 | -0.000739 | +0.001888 | +0.012936 |
| OUTPUT:open | -0.005548 | +0.024322 | -0.009284 | -0.012525 |
| OUTPUT:partial | +0.077175 | +0.074077 | +0.097242 | +0.073514 |
| OUTPUT:scale | +0.020009 | +0.033044 | +0.081448 | +0.040639 |
| OUTPUT:set | -0.007871 | +0.032239 | +0.024978 | +0.029496 |
| OUTPUT:simple | +0.022941 | -0.001106 | +0.011964 | +0.018942 |
| OUTPUT:quality | -0.003051 | +0.014619 | -0.026255 | -0.033657 |

## Protocol and evidence

Processing time 2159.307s (35.99min), with variable external GPU contention. All four fits:585 successful updates,0 skipped. Peak allocated GiB: depth4_seed42=1.026, depth12_seed42=1.843, depth4_seed43=1.026, depth12_seed43=1.843. Every trainable block had a finite positive gradient at first update; earliest block8/0 parameter changed. Both pairs used byte-identical warm checkpoints and identical training ID orders in all3 epochs.

Train1553-only geometry cleaner/median/mean/std yields766; common40epoch fresh warm head perseed,3 fixed image epochs, no epoch selection. Organizer RGB6views336, pinned externalDINO-B; last4vsall12 blocks+norm/head trainable, patch/position/CLS frozen both. Backbone eval mode and nonreentrant checkpointing both. B2acc4 weighted by actual samples including final1. GradScaler1024 fixed from resource test differs historical65536. Calibration_v2 fitted only500cal;1021screen is reused development, and seeds are not independent datasets. No production-stack comparison or leaderboard action.

Raw quality AP changes -0.003051 / +0.014619 despite lower quality F1 in both. This is not proof that quality contains no useful signal. Strongest consistent AP+F1 defect improvements are partial and scale. A separately preregistered production comparison on rows outside current head training would be needed before promotion; do not select new expert thresholds on this screen.

Primary results SHA256 `1c49211c9b9b6d340201cbf743ea62078760ae7fd12b02ada06f4c86bc94da43`. Source `6d806d073ea3c8864658d6a63ece0f43431f8c679a68778d385f6aadb4ca3955`; config `506f77852049616ea813ebfc438a377e0e8bb2dad509b81ac195dbbf5c8b4d6e`. See completion_audit.json for exact prediction/checkpoint hashes and independent saved-array consistency checks. Model files remain in `/mnt/c/Users/doly2/ai_challenge_artifacts/dino_dense_depth_screen_r01/models`; no frozen histories were altered.
