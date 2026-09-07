# Prepared TRELLIS T4 encoder smoke

**Prepared only; not run.** This is the next candidate only after EVA. It contains the SHA-pinned encoder checkpoint, isolated encoder source, and one prepared real 64³ surface-occupancy NPZ.

In a fresh Colab T4 kernel, run exactly:

```bash
cd /content/single19_trellis_colab_smoke_package
timeout 300s python run_colab_smoke.py
```

The program refuses non-T4 devices, requires at least 4.5 GiB free GPU memory, verifies the full checkpoint SHA-256, requires exact 74-key/shape strict loading, and records posterior-mean shape, finite values, and exact repeatability. It runs no decoder, full cache, training, watcher, or remote dispatch.

`timeout 300s` is the hard kernel deadline. A missing `colab_smoke_result.json` means there is no completed result.
