# Independent pre-run audit: DINO 6 versus 12 views

Status: **blocked before head execution pending source corrections**. No performance values were inspected or produced by this audit.

## Verified causal properties

- Camera slots 0–5 are the existing six canonical axis bases. Slots 6–11 are explicit normalized diagonal directions; all twelve bases are checked orthonormal.
- `prepare_mesh(... normalization='sphere')` performs one common sphere fit before every camera. There is no per-view fit or clipping in the Python wrapper. Empty individual views are retained; only an all-twelve-empty object fails.
- The frozen DINO extractor processes all twelve images from each saved render item together into one `[N,12,2048]` cache. The head's six-view arm is `features[:, :6]` from this cache. It does not use historical PNGs or a separately extracted six-view cache, which avoids batch-size-dependent backbone differences between arms.
- The head constructs one initial state per seed and reloads it for both arms. Train IDs/order, geometry, loss, optimizer, schedule, epoch budget and calibration rows are shared. No `train_views=6` default is involved.

## Blocking issues in reviewed revision

1. The model is left in training mode during calibration and final forward passes. `FrozenViewHead` contains dropout, so metrics and epoch selection are stochastic and consume different random streams for six and twelve views. Set `model.eval()` around each calibration/final inference and restore `model.train()` before the next training epoch.
2. `if out.exists() or models.exists()` rejects the already-created preregistration report directory. Permit the prepared report directory while failing closed if result/prediction/partial artifacts or the model directory already exist.

## Required provenance guards

- Pin and verify hashes of render `complete.json`, render config/runner/native C++ source, feature config/extractor, `features.npy`, `ids.csv`, geometry package, manifest, labels and head source before execution. The reviewed head checks feature shape/order but only records the feature-complete hash.
- Replay geometry-package `y` against canonical labels in manifest order. Its ID check alone cannot detect a stale/misordered target matrix.
- The reviewed extractor config points to `data/dino_twelve_view_render_screen_r01`, while the current 16-object probe config writes `data/dino_twelve_view_render_resource_r01`. A later full-cache config is acceptable, but the executed path must refer to its own completed 3,074-row render artifact rather than the probe path.

## Interpretation limits

The fixed row order is repeated for all eight epochs. That is matched between arms and supports a causal comparison within this exact training regime, but it does not reproduce a historical head trained with per-epoch reshuffling. Resetting the initial state and seed is necessary, though dropout tensors have different shapes for 6 and 12 views, so optimization trajectories need not share identical random masks. Multiple preregistered seeds and paired held-row intervals remain necessary. Screen1021 is reused development data.

## Resolution revision

Ownership transferred to this auditor after the initial review. Runner SHA `7095de8134a7a82e86f9c2c5d0f608c50156225880159e5ffb74df8e132915af` resolves both blockers before preregistration and before metrics. It additionally replays packaged targets against canonical labels, keeps the already standardized/clipped geometry package unchanged, requires hashes for every primary input, checks finite loss, and records per-label score decomposition, quality confusion, transitions, and a 1,000-draw paired conditional interval. Custom NumPy bootstrap scoring matches `competition_score` exactly in deterministic tests. Execution remains pending the completed feature cache and central preregistration.
