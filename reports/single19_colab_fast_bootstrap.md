# Fast existing-runtime bootstrap: ready, no allocation performed

The existing 61 MB bundle remains unchanged. A small overlay adds parallel PNG downloads and an early GPU gradient preflight, without Drive, FUSE or rclone. Local validation verified all 40 bundle-file hashes, all 8,964 PNG manifest IDs and original fold counts. Five CPU unit tests pass; five new scripts and the updated base uploader compile. No local GPU or remote runtime was started during preparation.

Stage into an already existing runtime:

```bash
.venv/bin/python scripts/single19_colab_fast_stage.py --session EXISTING_SESSION
# Add --resume only when safely resuming staging in the same fresh directory.
```

This reuses `single19_colab_upload.py --stage-only`, then uploads three implementation files, their SHA256 manifest and the dispatch script. It does not allocate or train. After staging, execute in the existing runtime kernel:

```python
%run /content/single19_aug/fast_dispatch.py
```

Alternatively run the local `scripts/single19_colab_fast_dispatch.py` through the existing Colab CLI exec command. The foreground dispatcher streams bootstrap, download, smoke and training output to the kernel/CLI while flushing the same lines to `/content/single19_aug/job.log`. `job_status.json` records the latest stage; `complete.json` exists only after required model/prediction/history outputs exist. Exclusive dispatch and job claims reject duplicates, including stale handles; inspect such a handle rather than automatically retrying it.

Sequence:

1. Verify existing chunks/archive, extract the unchanged original bundle, verify overlay hashes and then every original bundle file.
2. Verify unique label/fold/PNG IDs, 5,961 training rows (folds 1 and 2) and 3,003 validation rows (fold 0). Select the first two training rows in original dataset order. Their PNG payload is only 509,184 bytes; both are outside fold 0. Save these exact IDs and purpose in `early_subset.json`.
3. Submit those two downloads first, then all remaining PNGs to one 16-thread pool. Each uses exact organizer TAR byte ranges and original SHA256; concurrent requests never own the same destination. Downloads overlap dependency installation and exact-revision HF weight download.
4. Install the existing dependency recipe (`timm==1.0.29`, remaining existing libraries). Fetch SigLIP config and safetensors at revision `5269a45a3c4b03a8efae511eac9bcacdf4bf55e9`, then force offline execution. A process-local timm overlay fixes that revision for both smoke and training, since the historical bundle's cache config does not contain `weight_revision`. No original source or cache metadata is rewritten.
5. Run the original bundled fine-tuner with its same architecture, metric loss, training-population loss weights, source head, normal reflection, four trainable final blocks, batch 1, accumulation 8, workers 2, scale 1024 and three-epoch scheduler. Only in this preflight, replace the training loader dataset with the two-row Subset. Run three epochs of two steps; existing smoke assertions require finite nonzero backbone gradients and actual backbone updates. This is **not a benchmark or a replay of the original sampler**. It avoids downloading roughly 96 prefetched sampler rows and remains isolated from validation. No smoke weights carry into training.
6. Wait for every PNG future and re-hash all 8,964 files. Only then launch a fresh full fine-tuner process with the original unmodified full loaders and three epochs. Save normal original metric/normal-flip outputs in `result/`.

Early IDs: `000ad3b9-75cf-4b8f-9786-de63f9a8ffa8`, `0012e069-5caf-44fd-85e4-9a38f6eefd2e`. Their labels are real training labels; calibration/validation rows never enter the preflight loss. The original training-population geometry and class statistics are preserved.

Remaining runtime risks: dependency installation, network throughput and runtime loss are external uncertainties; this preparation does not establish a GPU smoke pass or guarantee runtime persistence. Existing smoke validates a tracked trainable backbone tensor, not every trainable parameter. A fresh failure requires inspecting durable status before any new dispatch.

The base uploader now uses the existing process-local bounded CLI wrapper by default (`--unbounded-cli` is an explicit opt-out), and requires an explicit remote `READY` marker before uploading. Overlay upload errors and streamed runtime logs redact runtime-proxy tokens. A unit test verifies failure-output redaction.

Pre-dispatch read-only review additionally inspected the actual archived fine-tuner and model, rather than assuming current source compatibility. All wrapper flags exist in that archived version. Dataset construction does not open absent PNGs, smoke never iterates the validation loader, and Subset limits all worker prefetch to the two downloaded training objects. Full mode runs in a fresh Python process, restoring the original full training loader. The installed timm HF loader supports the explicit `@revision` identifier and cached safetensors; the exact revision's safetensors file also exists in the previously used local cache. No additional proven launch blocker was found; no remote calls or GPU operations were used for this review.
