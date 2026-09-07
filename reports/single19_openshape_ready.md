# OpenShape standalone compact gate — CPU preparation

Not armed. No GPU smoke, training, or weight download has been performed. CPU cache and package are complete; readiness still requires independent exact-hash review.

One standalone OpenShape PointBERT model with 10,000 area-sampled XYZ points, neutral RGB and six raw vertex centroid/extent scalars. Same disjoint 1553 train / 500 calibration / 1021 screen IDs as prior compact gates; this is reused development data. Frozen control and full encoder adaptation start from the same pretrained weights and the same per-seed head after eight warmup epochs. Both then train three epochs with identical head optimizer and schedule, seeds 42/43. BatchNorm running statistics stay frozen in both arms. Surface points lose mesh connectivity; improvement on open/intersection is a hypothesis.

Mandatory CPU cache uses stable per-item sampling and stores all 3074 float32 point tensors once. Content identity covers ordered IDs, raw NPZ hashes, sampler source hash and point count. Every row and the whole array have SHA256 checks. Only an atomic complete manifest makes the cache usable; incomplete or existing paths are never overwritten automatically. Cached dataset tests preserve subset order and copy rows before tensor use. Per-item FPS has isolated RNG and is independent of model seed, batch order and workers.

Future launcher first checks source/package/cache review and all cache hashes, then takes the shared GPU lease. It requires 6 GiB free, runs a two-step real gradient smoke under a 5 GiB cap, and only after success starts the prescribed four fits. No other jobs are stopped or retried. Full training remains unauthorized to launch until independent review and parent dispatch instruction.

Validation uses final epoch, calibration-only blend/threshold selection, all-label AP and paired screen bootstrap with fixed calibration. Advance requires mean score gain at least 0.30, both seeds positive, quality AP nondecreasing, positive average AP gain on open/intersection/lowpoly, and absolute mean screen score at least 13.47. This does not establish the >19 goal.

CPU evidence: 10 tests pass in reports/single19_openshape_all_tests.log. Chunked sampler is bitwise equivalent to the original on a 70,001-face synthetic case and three real train objects. Largest compact mesh, 7,716,438 faces: 5.65 seconds and 877 MiB peak RSS in a single-worker feasibility check. Full cache: all 3074 rows verified, 737,760,128 bytes, 238.01 seconds, peak RSS 1545.67 MiB. Resource record: reports/single19_openshape_point_cache.json.
