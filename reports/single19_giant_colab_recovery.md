# Giant current-T4 watcher: collection and recovery

Previous watcher PID466487/tool session88222 was stopped by the parent while still waiting, before remote mutations. It is NOT currently armed. Reviewed replacement transport and new package await independent PASS and parent-controlled rearm on named assignment `single19-ui`. It waits for local previous exec PID428781 (captured starttime19861600 and command hash), same assignment endpoint, real `/content/single19_aug/complete.json` success, and independent PASS matching archive0c6a102261a9c0012882ba5d46ee2341af0ca426c9068b971b5d59cfc75ac308. Poll30seconds, dependency deadline4hours. It does not restart or interrupt the current epoch3 job.

Local authoritative watcher files:

- `reports/single19_giant_colab_watch_status.json`: current stage/failure.
- `reports/single19_giant_colab_watch_provenance.json`: exact source/archive fingerprints, PID identity and hashed assignment identity.
- `reports/single19_giant_colab_watch.log`: redacted progress/CLI output.
- `reports/single19_giant_colab_watch.claim`: exclusive durable owner PID; **never delete to retry automatically**.

Remote files after authorized post-job dispatch:

- `/content/single19_giant_transfer/status.json`: orchestration stage: verify_current_cache → download_pinned_safetensors_only → runner_smoke_then_full → complete/failed.
- `/content/single19_giant_transfer/job.log`: child output, including smoke/training progress.
- `/content/single19_giant_transfer/dispatch.claim`: exclusive dispatch; its existence prohibits blind redispatch.
- `/content/single19_giant_compact/manifest.json`: immutable package file hashes; package is43files plusmanifest.
- `/content/single19_giant_compact_result/status.json`: actual model-run stage. Treat `complete` here plus both-seed/two-model results as success; CLI exit0 alone is insufficient.
- Result `so400m_smoke.json`, `giant_smoke.json`: peak/reserved memory, backbone/pool update and frozen-invariance checks. Both must exist and pass before full fits.
- Result `provenance.json`, `results.json`, `decision.json`, `paired_ci.json`: first collection priority (small JSONs).
- Result `so400m_42.npz`, `so400m_43.npz`, `giant_42.npz`, `giant_43.npz`: exact cal/screen probabilities, labels, IDs, calibration parameters; collect for independent paired audit.
- Result `*_adapter.pt`: trainable encoder tensors+head only, not standalone full checkpoints. Reconstruction requires exact pinned pretrained weights and packaged geometry. Fetch only after a useful result; preserve remote files otherwise.
- Result `*_features.npy`: diagnostic frozen descriptors; avoid redundant transfers unless needed.

Read progress via the existing read-only Contents API, using the current named session/fresh proxy helper. Do not enqueue a kernel status cell while the long dispatch exec is still running. A transport error or stale CLI handle does not establish VM/worker death. After completion, read-only CLI downloads are appropriate; hash downloaded files and verify exact3074 package IDs and **calibration500 + screen1021 =1521 predictions per NPZ**. The independent audit must align IDs, not row assumptions alone.

Fail-closed behavior: missing/mismatched assignment, reused PID, package/source drift, failed previous job, insufficient disk/GPU, cache/hash mismatch, missing explicit CLI marker or command deadline stops the local pipeline. It never allocates another runtime, alters OAuth, mounts Drive, synthesizes a restore marker, or uploads the3.5GB PNG cache. Current-cache mode requires exact original bundleSHA8467bd42eda72a35d7b9d170e166b966c2ef3dc171cf9ed2278f3266c241d50a, images_complete8964 and actual previous-job success, followed by all3074 PNG SHA checks.

On ambiguous upload/exec timeout, inspect existing remote stage/result files and child liveness before any decision. A closed CLI connection need not stop remote work. The remote child timeout reports failure but does not promise that the child has terminated; never dispatch another copy while this is unresolved. Do not remove claims, output directories or overwrite package/code to resume. A reviewed manual recovery requires a newly specified action and ownership/liveness check; keep the failed artifacts intact.

The existing watcher log contains a rejected duplicate-claim traceback after initial queued status. This does not by itself mean the durable owner466487 failed: check its PID identity and current status. No duplicate live watcher was found at handoff.

New transport: `scripts/single19_colab_fresh_transport.py` directly consumes a fresh existing-assignment proxy in memory; it never invokes the CLI app/session sync/credential acquisition/history writes. Both upload and exec require exact endpoint identity; exec attaches to saved kernel/session and closes its connection with shutdown_kernel=False. Four offline tests include unchanged real temporary SDK StateStore bytes.

Collection authority: `artifacts_manifest.json` is atomically written BEFORE runner status complete. It declares all14 required files (6JSON,4NPZ,4adaptercheckpoints) with bytes/SHA and package manifest/archive/source SHA. Verify this manifest first and compare downloaded small artifact bytes. It intentionally excludes mutable status.json to avoid a hash cycle. Missing/tampered artifacts prevent final completion.
