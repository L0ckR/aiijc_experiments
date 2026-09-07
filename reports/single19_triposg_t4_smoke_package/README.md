# Prepared TripoSG T4 smoke

**Prepared only, strictly after EVA.** No Colab, GPU, watcher, download, or current-job change occurred. In a fresh T4 session, an approved reviewer may run `timeout 300s python run_smoke.py --execute`.

The runner checks T4 and 9GiB free memory, installs an ABI-matched official `torch-cluster` binary, validates deterministic native FPS, downloads only the pinned VAE at execution, verifies its full SHA and exact 125 encoder+quant tensor subset, and runs one encoder+quant posterior-parameter forward twice under an efficient-SDPA-only context. Decoder and post-quant tensors are excluded by key prefix. This is a preparation package, not a GPU readiness claim.
