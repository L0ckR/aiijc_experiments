# Preparation and alternative cost

CPU ID/path preflight: 8964 train IDs from the label-free geometry cache; 669 test IDs read using only item_id. Two pinned PAQA caches cover exactly 6077 distinct train objects. Missing: 2887 train +669 test =3556. Every required mesh NPZ exists; no stem collisions across train/test roots. New outputs are train_features.npz, test_features.npz, and missing_features.npz. Original cache rows are reused without recomputation. No fitting or GPU inference occurred during preparation.

The new runner retains original PAQA backend and weights, validates first16 against r03 using previously declared .003 embedding/.001 score and 1e-5 within-process tolerances, and uses two CPU prep processes with four pending jobs. Original fold0 measured 3003 objects in246s with four workers; conservative two-worker estimate under concurrent CPU training is5–10min, not measured runtime.

DINO12 alternative: only3074 objects currently cached, leaving5890train+669test=6559. Observed original3074 render time310.22s with8workers and GPU extraction376.53s implies approximately11min8-worker render +13.4minGPU; two-worker rendering could be~44min, scaling estimate only. Current render cache494MiB and feature cache145MiB imply roughly1.1GiB additional PNGs and.3GiB features.

Existing `20260907_dino_twelve_view_experts_r01/results.json` does not justify extension: abstract/noisy union score delta−.0119334/−.00402584 across seeds; noisy alone−.0065146/−.0148065; abstract alone−.0054188/+.0107807. This is saved reused-screen evidence, not new measurement. No DINO job launched; test complementary blending on existing screen before incurring extension cost.
