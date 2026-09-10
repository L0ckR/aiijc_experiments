# PointNeXt extension readiness — read-only inventory

{
  "fold_rows": 8964,
  "known": 3074,
  "missing": 5890,
  "available": 5890,
  "duplicates": 0,
  "missing_meshes": [],
  "mesh_bytes": 15361032432,
  "max_mesh_bytes": 431689167,
  "example_paths": [
    "data/AIC_data/train/0001be62-bf9c-4c15-8a09-dce209be9715.npz",
    "data/AIC_data/train/002b097b-4237-4610-952c-6095d48fb7a0.npz",
    "data/AIC_data/train/003fb77f-53a7-44bd-ac96-25b2cbc47f43.npz"
  ],
  "linux_free": 7353892864,
  "windows_free": 215084171264,
  "prior_sampler_seconds": 238.00793124100892,
  "prior_rss_mib": 1545.671875,
  "prior_sampler_sha": "7d121a0761d51c2d47a4bda93d396f077d501c489b323deb663fdaf4e9fb6a23",
  "actual_sampler_sha": "7d121a0761d51c2d47a4bda93d396f077d501c489b323deb663fdaf4e9fb6a23"
}


## Exact lineage and safe continuation

- Producer: `scripts/single19_openshape_cache.py` → `src/single19_openshape_cache.py:build_cache` → `src/single19_openshape_gate.py:sample_item`. Packaged configuration: `reports/single19_openshape_package/config.json`; original completion summary: `reports/single19_openshape_point_cache.json`.
- Sampler source still matches original SHA `7d121a0761d51c2d47a4bda93d396f077d501c489b323deb663fdaf4e9fb6a23`. Complete manifest SHA `a89ce0081be65064726675bc26b454d9ffc842ca1bc3520e2fc0343db9551e4a`.
- Exact recipe: all valid triangles, float64 doubled area in chunks of65536; NumPy default_rng(seed derived from SHA256(`single19-openshape:`+item_id)); area-proportional10000 face draws and square-root barycentric draws; center by sampled-point mean and divide by sampled-cloud maximum radius; float32 XYZ plus constant0.4 RGB, stored `[6,10000]`. No face cap in this actual sampler. It discards connectivity and real color and normalizes away absolute size. Small components can receive no samples; coordinate/face reordering changes sampling. Do not silently replace normalization or sampler with another version.
- PointNeXt downstream: CPU native torch_cluster FPS1024, `random_start=False`, then the exact isolated Torch2.1cu118 FP32 batch1/TF32off frozen encoder. 64×1024 local,64×3 position,bool64 mask,native1024 global. Same-stage mean is derived later. Source `scripts/extract_pointnext_native_local3074_r01.py`; parent reports701.943seconds for3074. This is distinct from NumPy mesh sampling.

## Minimal next resource (not executed)

New versioned wrapper should call the existing `sample_item` unchanged, using main Python3.12 for mesh-cache construction (`hashlib.file_digest` in build_cache requires3.11+). Avoid the old CLI directly: it hardcodes a3074 package and overwrites its historical summary path. Keep legacy files immutable.

Predeclare first16 originaltrain known IDs plus first16 `folds.csv` IDs outside3074, without opening label CSV. Hash the32 mesh inputs, source, runtime/NumPy version, manifest and prior point-cache rows before execution. Resample known16 and require byte-exact `[6,10000]` equality/rowSHA; only then sample16 unseen objects and measure time/RSS. No GPU needed for this prerequisite. Proposed command for a newly reviewed wrapper: `.venv/bin/python scripts/extend_pointnext_points_resource_r01.py --config experiments/dino/reports/20260910_pointnext_points_extension_resource_r01/config.json` (these files are NOT created or launched by this read-only task).

After a pass, build separate5890-only content-addressed cache under `/mnt/c/Users/doly2/ai_challenge_artifacts/pointnext_points_extension_r01`; do not overwrite/concatenate old cache in place. Pin every mesh SHA and output row SHA. PointNeXt extraction consumes new rows with known16 replay plus original cache lineage. Any missing/invalid mesh or replay difference fails closed. Native env can read the finalized float32 cache without NumPy resampling.

## Budget and limits

Existing3074 mesh sampling:238.008s and1545.672MiB peakRSS,737760128byte output. Linear5890 estimate456s (~7.6min), not a measured extension runtime;15.36GB compressed mesh input and a432MB largest mesh can alter this. Use sequential sampler initially with its explicit3GiB RSS guard;16+16 resource decides whether larger cases require a separately reviewed resource revision. Missing points require1,413,600,128bytes (~1.317GiB); local descriptors add roughly1.57GB plus small XYZ/mask/global arrays. Current Windows free215.08GB; no need to duplicate existing meshes/weights. Downstream frozen encoding linear estimate1345s (~22.4min) from completed701.943s/3074, sharing GPU can change it. No new labels, metrics, sampling, feature inference or fitting occurred here; only filesystem inventory/source reading.
