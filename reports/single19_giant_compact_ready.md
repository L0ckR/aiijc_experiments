# Colab-ready compact supervised encoder comparison (not dispatched)

Prepared package: `reports/single19_giant_compact_package.tar.gz`. Stage and extract into a NEW `/content/single19_giant_compact` directory. Keep restored organizer images in `/content/single19_restored/images`; runner requires its existing `drive_cache_v2_complete.json` and independently checks all3074 required PNG hashes. Alternative verified restore root may be supplied explicitly. It never mounts Drive or touches authentication, existing runtime processes, guarded local trainers, or queued watchers.

Existing restore interface if a new runtime needs restoration (not executed here):

```
python scripts/single19_drive_bootstrap_v2.py --base /content/drive/MyDrive/ai_challenge_main_stage/cache_v1 --addon /content/drive/MyDrive/ai_challenge_main_stage/cache_addon_v2_40678d0df9c6 --stage /content/single19_drive_local_v2 --output /content/single19_restored
```

The package contains precomputed train-only geometry, exact3074 labels/IDs/folds and source hashes, no PNGs or model weights. Its script verifies every packaged file before running. It contains only four runtime/support scripts and project source modules, not live outputs. Required runtime dependencies: existing Colab torch/torchvision, timm1.0.29, numpy,pandas,scipy,scikit-learn,iterative-stratification,tqdm. Do not reinstall CUDA/PyTorch blindly. Installed-timm compatibility was checked locally; real Colab gradient/resource smoke is still pending.

Weights must be staged separately after approval. Exact snapshots:

- `timm/vit_so400m_patch16_siglip_384.v2_webli` @5269a45a3c4b03a8efae511eac9bcacdf4bf55e9; safetensors SHA542bac8ad54c1effc887315d3d6448fed01a26c900064bc47f342ed5e3e5fb62.
- `timm/vit_giantopt_patch16_siglip_384.v2_webli` @4776c4a3e299fc5c8545608474c92d8b3a748040; SHA877646a6cefcf0274f12387708b28435c8da7a8283ee5e0f6bfdfe75a7eb01a6.

The runner downloads nothing: it requires canonical HF snapshot paths, validates complete safetensors against official LFS hashes, and loads exact local files with offline mode. If approved later, `huggingface_hub.snapshot_download` can fetch these revisions with allow_patterns=['model.safetensors','config.json']; this preparation did not fetch weights.

Future run command, NOT executed:

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -u /content/single19_giant_compact/scripts/single19_giant_compact.py run --package /content/single19_giant_compact --restored /content/single19_restored --output /content/single19_giant_compact_result
```

Fresh output is an exclusive claim; duplicate dispatch fails. Both real2step smokes precede descriptor extraction and head training. Each requires12GiB free and allocator cap11GiB; the script never waits/restarts other jobs. Smoke checks actual last4 and pool gradients/updates, all frozen tensor fingerprints and peak memory. NoGC,6views384, float32 weights/autocast/float16 descriptor rounding. Giant peak8–11GiB remains an estimate. All phases run sequentially to fit16GiB; CPU warmup uses2threads.

Both encoder branches independently extract identical-ID descriptors. Own heads receive8epochs/batch64/metricBCE, seeds42/43; equal-shaped head tensors initialize identically from a common reference, while2304/3072 input projections have necessarily different shapes. Reset RNG before CPU warmup and fine-tuning. Then each fresh encoder is initialized from its own exact pretrained weights, receives its own warmed head, and trains last4+norm+pool for exactly1epoch with cosine horizon3, batch1/accumulation8/lr1e-5 and head5e-5. No head or encoder reuse across seeds and no screen-dependent early selection.

Training uses1553fold2 rows; calibration500fold1; screen1021fold1. The package's train-only geometry scaler and metric positive/label weights exclude cal/screen. Historical feature selection is reused and acknowledged. Final cal/screen predictions, thresholds/qualityrule, result metrics and qualityAP,200 paired row-bootstrap CI, adapter checkpoints and stage logs are retained. Only adapters and heads are checkpointed; immutable pretrained weights plus package geometry are needed to reconstruct a model. Advance requires>=.15 mean score gain,2/2positive and nonnegative mean qualityAP delta. This reused development screen does not establish holdout/LB performance.

CPU verification:8 tests PASS, exact split rejection, pinned path rejection, commonhead initialization/RNG equality, actual narrow timm gradient path/frozen invariance. Real3074 PNG hashes and local package manifest verified during preparation. No GPU, cloud allocation, upload or dispatch occurred.

V2 completion is fail-closed: complete/verified true, rows8964/files9045/archives20, pinned manifest40678d0df9c69741c6437ac6f5282dfccef1377c04df7da8303e5b07428c0604. A legacy marker does not authorize execution; no synthetic legacy marker is created. Individual3074 PNG SHA preflight remains mandatory.

Resource audit: before starting the runner, require27,354,000,000 bytes (27.354 decimal GB) of free local Colab disk. Runtime checks this even when weights are already staged, a conservative safety margin. Future Giant download allow_patterns is exactly model.safetensors and config.json:4,654,687,240-byte weights, no duplicate .bin or full multimodal checkpoint. Runner itself never downloads. Common-head RNG is isolated with fork_rng and equal-shaped tensors copied from the same seeded reference; CPU dropout RNG resets before each warmup, independently tested. Unequal input projections remain the intended architecture difference.

Final artifact inventory is atomic before statuscomplete: artifacts_manifest.json with exact14 required JSON/NPZ/adapter files, bytecounts/SHA and package/source identity. Current-fast mode is explicit; its exact original bundle8467... and successful previous-job marker replace v2 restoration only on the existing runtime, never with a synthetic marker. Latest archive/source hashes are in single19_giant_compact_preparation.json; do not use an earlier package.
