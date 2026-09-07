# Normal diffusion response screen

All 3074 raw PNG sheets passed the finite, ratio-range and monotone-energy guards; `response_features.npy` is 3074×6×8. The matched full response branch scored +0.032195 against raw-only for seed42 and -0.018881 for seed43; quality AP fell in both. It is not promoted.

Descriptively, `lowpoly` and `set` F1, plus `intersection` and `open` AP, are positive in both seeds against both raw-only and zero controls. These are posthoc per-label observations, not a defect expert or an independent confirmation.

`response_standardization.npz` contains train1553 mean/std arrays. Raw-only preserves each view's channels area/valid/log1p(E0) in place and zeros only five response-ratio channels; the identity assertion passed.
