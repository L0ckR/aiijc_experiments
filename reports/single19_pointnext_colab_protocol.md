# PointNeXt isolated Colab package — prepared, not dispatched

Prepared a future dedicated T4 environment without modifying the current Python/CUDA installation. Official compatible wheels exist for CPython3.12/Linux: PyTorch2.5.1+cu124, torch-geometric2.6.1, torch_cluster1.6.3+pt25cu124 and torch_scatter2.1.2+pt25cu124. Complete transitive dependencies have exact versions and SHA256 hashes in `single19_pointnext_colab_package/requirements.lock`; binary-only `pip --require-hashes` is mandatory. Native wheel indices came from the official [PyG torch2.5.1 CUDA12.4 index](https://data.pyg.org/whl/torch-2.5.1+cu124.html); the torch wheel URL/hash comes from the official PyTorch index.

Verified hashes:

- torch: `bf6484bfe5bc4f92a4a1a1bf553041505e19a911f717065330eb061afe0e14d7`
- torch_cluster: `70b4addff5129db8eb0600f085b98c046fd7d597470b805ff2e349b3b4954f0a`
- torch_scatter: `47887eb05578ffefee4eac15fb1d16f53e2601f4300f9c459bca4a74b7c6d4d3`

Resolution downloaded native wheels≈13.6MiB and torch866.1MiB into the resolver cache for wheel metadata/hashes; nothing was installed in the active environment. The package itself is≈17.4MB, including the pinned18.2MB pretrained safetensors, exact3074-row data/geometry/split and source. It does not include Giant/OpenShape encoder weights or any images.

## Required staging

Stage the archive to a fresh package directory and the existing immutable737,760,128-byte sampled-point cache separately. External cache source: `data/single19_openshape_points/63c14e5e7534ac1c84d47514d3d985c7fdf67c11884c2441967e2774e317167c/{points.npy,complete.json}`. This reuses only deterministic geometric input data, not OpenShape learned features/weights. No duplicate extraction or current GPU task is launched.

The outer bootstrap requires CPython3.12, a fresh `/content/single19_pointnext_*` root and16GiB free disk. It creates a separate venv, installs only the hash-locked binary wheels, verifies the installed PointNeXt source hashes, and records versions. The base Colab environment stays unchanged. The runner refuses an already active GPU process; it is for a dedicated future T4.

## Mandatory runtime order

1. Package inventory/SHA and complete point-cache/3074 per-row hashes; exact1553fold2train/500fold1cal/1021screen; train-only six raw centroid/extent geometry statistics.
2. Strict96-key safetensors loading with no renamed/dropped keys.
3. Native/reference CPU FPS/uncapped-radius/scatter checks on synthetic points including ties and >32-neighbor truncation, plus2 real training objects. Record actual pretrained CPU/reference embedding differences; CPU KDTree truncation is unordered, so capped CPU neighborhoods are checked for valid subset/count, not input-order identity.
4. Verify T4, no competing GPU process, ≥4.5GiB free, allocator cap3.5GiB. Exact native/reference GPU grouping checks and CUDA-native versus input-order-reference pretrained embedding tolerance3e-4/3e-5.
5. Fixed-start native FPS10000→1024 cache; then exactly2 optimizer-step smoke (8minibatches×4, accumulation4). Real stem/global-SA/head gradients, parameter changes, finite loss and unchanged BNbuffers are required.
6. Fresh own head8-epoch warmup. Frozen versus adapted encoder, identical warmed heads/initial seeds/order,3epochs with horizon3, seeds42/43. Both encoder.eval to freeze BN/dropout; adapted arm keeps gradients. One joint1024+6→256→11 head, no images/ensemble. Save matching warm-head SHA.
7. Calibration-only quality rule/thresholds; untouched screen predictions/AP/score; paired200-resample CI. Advance only meanΔ≥.30, both seedspositive, qualityAP mean nonnegative, open/intersection/lowpoly AP mean positive and absolute candidate mean≥13.47. Atomic result manifest precedes complete.

The gate has a4hour runtime alarm; bootstrap installation has40minute timeout. Any missing dependency, version/source/hash mismatch, grouping mismatch, memory failure or smoke failure stops the run. No automatic retry/alternate grouping/parameter sweep. Local tests verify inert bootstrap, hash/path/inventory rejection and prerequisite ordering; they do **not** certify native execution in the future venv.

**Native/reference semantics remain an explicit unresolved runtime gate.** [Official CPU radius source](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/csrc/cpu/radius_cpu.cpp) uses unordered KDTree results, so its capped neighbor identities may legitimately differ. This backend difference is explicitly recorded. CUDA training still must match the input-order reference exactly for grouped neighbor sets and within tolerance for embeddings; tied FPS mismatches reject the gate. Available wheels and a resolved lock are not claims that this check or the GPU smoke already passed. Native execution has not been attempted here; Colab and training remain unstarted.

Future command after separately authorized staging and independent review:

```bash
python /content/single19_pointnext_package/bootstrap.py --execute \
  --package /content/single19_pointnext_package \
  --points-cache /content/single19_pointnext_points \
  --root /content/single19_pointnext_isolated
```

Exact archive/manifest SHA and status are in `reports/single19_pointnext_colab_preparation.json`. `scripts/single19_pointnext_colab_pack.py` makes deterministic tar/gzip archives. This is conditional launch preparation, not an established successful model or a reason to duplicate current Giant/OpenShape runs.
