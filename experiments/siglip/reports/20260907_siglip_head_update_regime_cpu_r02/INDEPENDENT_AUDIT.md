# Independent audit

The r01 seed43 warm-order bug is corrected. The runner uses the original natural train sequence with `shuffle=True` and one seeded DataLoader generator that advances across all eight epochs. Saved warm binaries now exactly match the historical selected predictions for both seeds; warm scores are **13.625639/13.546130**.

All four arm NPZ files have exact IDs and labels. Calibration-only thresholds, screen binaries and metrics replay exactly. Acc4 records 389 updates with a final one-row window; acc64 records 25 updates with a final 17-row window.

Direct acc64-minus-acc4 score differences are **+0.184566/+0.091865**, but both paired intervals cross zero. Acc64 is +0.028812 versus warm for seed42 and −0.053188 for seed43. The corrected run therefore supports only a directional optimization-regime preference, not a validated gain. Accumulation and optimizer-step count change together.
