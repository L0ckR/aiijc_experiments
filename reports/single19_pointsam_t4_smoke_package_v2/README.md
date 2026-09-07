# Point-SAM encoder-only T4 smoke v2

**Prepared only. It has not been dispatched, and this package has performed no
GPU, Colab, watcher, or remote action.** This is an independent successor to
`single19_pointsam_t4_smoke_package`; the original remains unchanged.

Run only after `Giant → EVA → TRELLIS → TripoSG → PointNeXt-v2` has a
machine-readable completed proof and the shared
`reports/single19_gpu_start.lease` can be exclusively locked. A fresh T4 must
have at least 11 GiB free. The exact command must be wrapped by `timeout 300s`:

```bash
timeout 300s python run_smoke.py --execute \
  --lease /content/reports/single19_gpu_start.lease \
  --priority-proof /content/reports/single19_gpu_priority.proof.json \
  --priority-signature /content/reports/single19_gpu_priority.proof.ed25519
```

The runner is inert without `--execute`. With it, it verifies this package's
hash inventory before any network operation. It accepts no alternate lease
path: `/tmp`, a basename-only match, a symlink, or any path other than the
literal canonical `/content/reports/single19_gpu_start.lease` fails. Queue
advancement also requires the canonical detached Ed25519 signature: its pinned
public key verifies a proof that binds every preceding candidate's identity,
`COMPLETE` status, and immutable artifact SHA-256. Unsigned or fabricated JSON
cannot satisfy this gate. The runner then verifies a clean Point-SAM
checkout at `25f4fd9675479f3c951e830771595855ff7ed466`, its torkit3d and Apex
submodule commits, and selected source-file hashes; builds exactly two native
wheels from those verified source trees; imports their compiled extensions;
then downloads exactly one 1,244,245,632-byte author checkpoint and checks its
SHA-256. It constructs `PointCloudEncoder` directly, strict-loads only its 484
`pc_encoder` tensors, and never instantiates `PointCloudSAM`, prompts, masks,
or a decoder.

The raw fixture is one pinned AIC mesh. It is deterministically triangle-surface
sampled to 10,000 XYZ points and augmented with neutral RGB 0.4. The source
config SHA and literal values must select **1024 groups × 256 neighbours**;
the README's 512×64 override always fails closed. Two no-grad forwards must
produce `[1, 1024, 256]`, finite values, and exact equality; peak allocated
CUDA memory must remain at or below 12 GiB. No cache, train step, or full-model
checkpoint load is permitted.
