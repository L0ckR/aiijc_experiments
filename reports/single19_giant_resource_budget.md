# Giant gate: disk feasible on recorded capacity, current Colab unverified

CPU-only audit. No weight download, GPU initialization, remote session call, credentials, package installation or current pipeline mutation. Official HF revision API metadata fetched with public unauthenticated requests; architecture instantiated only on torch meta device. Evidence: single19_giant_resource_metadata.json and single19_giant_resource_budget.json.

Official pinned Giant revision4776c4a3e299fc5c8545608474c92d8b3a748040:

- model.safetensors: **4,654,687,240bytes**, SHA256877646a6cefcf0274f12387708b28435c8da7a8283ee5e0f6bfdfe75a7eb01a6.
- config.json:579bytes.
- Entire snapshot: **9,309,518,159bytes**, because it also includes a4,654,827,230-byte pytorch_model.bin duplicate.
- SO400M pinned5269a45a3c4b03a8efae511eac9bcacdf4bf55e9: safetensors1,713,059,536bytes, config577bytes; whole snapshot3,426,218,649bytes.

Use exact revision and allow_patterns=['model.safetensors','config.json']; never fetch the whole snapshot by default. Minimal two-encoder payload6,367,747,932bytes. HF hub snapshot symlinks to blobs normally avoid a second permanent copy; budget still reserves one largest-file temporary copy conservatively.

Official sources: [Giant pinned API](https://huggingface.co/api/models/timm/vit_giantopt_patch16_siglip_384.v2_webli/revision/4776c4a3e299fc5c8545608474c92d8b3a748040?blobs=true), [Giant config](https://huggingface.co/timm/vit_giantopt_patch16_siglip_384.v2_webli/blob/4776c4a3e299fc5c8545608474c92d8b3a748040/config.json), [SO400M pinned API](https://huggingface.co/api/models/timm/vit_so400m_patch16_siglip_384.v2_webli/revision/5269a45a3c4b03a8efae511eac9bcacdf4bf55e9?blobs=true).

## Conservative fresh-stage disk budget

| Component | Decimal GB |
|---|---:|
| Drive staged archives + extracted files |7.134 |
| Minimal two-encoder weights/config |6.368 |
| Both3074×6 FP16 descriptor caches |.198 |
| Four trainable-only adapter checkpoints reserve |2.000 |
| Largest temporary weight copy reserve |4.655 |
| Package/environment reserve |2.000 |
| Remaining safety reserve |5.000 |
| **Required free before fresh stage** |**27.354** |

The earlier7.27GB Drive estimate included128MiB reserve; the table uses exact payload and a larger global reserve instead, avoiding double counting. The runner saves trainable_state adapters, not four full Giant backbones or Adam checkpoints. Saving full model/optimizer state would require a revised budget. Avoid duplicating HF cache into job folders.

Measured local filesystem free38,587,121,664bytes, so this conservative budget leaves11.233GB. Do not interpret this as authorization to download weights locally. Latest stored Colab disk reading is64,656,142,336bytes in single19_colab_runtime_06.log, file timestamp2026-09-06 16:45:09+03:00. It describes an earlier snapshot, **not verified current Colab capacity**. It would leave37.302GB under this budget if still representative. No numerical capacity from another runtime can authorize launch on a new target.

## Compatibility and fail-closed conditions

Local .venv: timm1.0.29, torch2.14.0, safetensors0.8.0; transformers absent. Exact Giant timm architecture meta instantiation succeeds:1,163,659,776parameters,40blocks,width1536,zero prefix tokens; attention pool28,329,984parameters and last4+norm113,329,152. The current gate uses timm with a local pinned safetensors file; transformers is not a dependency and substituting a Transformers model wrapper is not an equivalent untested shortcut. Target runtime dependency versions and architecture must be verified separately; local compatibility is not proof of remote installed packages.

Disk alone is not GPU feasibility: existing estimate requires12GiB free GPU and actual two-step peak<=11GiB; this audit neither measured nor weakened that gate. No current Colab disk check means current_colab_launch_permitted=false in the machine-readable budget. Before dispatch require a fresh filesystem free check against27,354,495,206bytes (or carefully measured incremental remaining artifacts), exact pinned SHA/size of both weights, target package validation and the independent real GPU smoke.

Integration issue reported to root: inspected Giant runner expected drive_restore_complete.json, whereas v2 restore emits drive_cache_v2_complete.json. Accept the pinned v2 completion only through a reviewed source change and a newly hashed package, alongside existing image SHA checks; do not manufacture a legacy marker. The root/owner may already be correcting this after the audit notification.
