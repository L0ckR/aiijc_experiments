# Independent base OOF/refit audit

Numerical and training-provenance PASS for all12 saved model fits. Maximum 16-row replay absolute error1.4901161193847656e-8, below1e-6. PAQA LR replay is exact for every fold and full refit. Input, configuration, runner, checkpoint and prediction hashes match recorded values. No fitting or metric selection was performed.

| Fold | Train rows | Held/test rows | Verified fits |
|---|---:|---:|---|
| 0 |5961|3003|PAQA11LR, zero42, zero43|
| 1 |5999|2965|PAQA11LR, zero42, zero43|
| 2 |5968|2996|PAQA11LR, zero42, zero43|
| full |8964|669|PAQA11LR, zero42, zero43|

Every checkpoint training-ID list exactly matches the intended training fold or full train set. OOF held IDs are excluded. Stored PAQA scaler means match only that training subset; canonical11 output order and fixedLR settings verified. OOF8964 and test669 arrays have expected shape, unique aligned IDs, finite bounded probabilities. Each saved model was replayed on first16 of its held/test block. Source fixed6epochs/Tmax8 and historical known-head maxabs0 remain documented.

Serialization blocker: original predictions.npz stores test_item_id with object dtype. Reading that field with allow_pickle=False raises ValueError. This audit used trusted local allow_pickle=True to inspect those IDs, not to alter predictions. Root was notified to create a separately pinned Unicode-ID archive preserving probability bits; until repaired this is not a clean downstream archive PASS. Original files were not edited.

Historical geometry766 preprocessing is preserved rather than refit per outer fold; originalfolds and recipe were used in project development. This audit verifies disjoint model fitting, not pristine external validation or score gain.
