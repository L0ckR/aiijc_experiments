# PointNeXt-S C64: blocked, not launch-ready

The permitted checkpoint was downloaded successfully: `data/pretrained/pointnext_sm_c64/model.safetensors`,18,172,424bytes, SHA256 `9379baa767b7120e55fe8a7b35228f15a57c1c8a5b392dd951bfbec41a328c7b`, pinned revision `90cdcfcb5caf9140d423eafa33902d0fcecd334a`. No other weights or datasets were downloaded.

Strict pretrained loading passed with identity state mapping: no renamed, omitted or randomly replaced tensors. The actual installed model produced finite2×1024 embeddings and finite nonzero stem/input gradients from2 real fold2 training point clouds. Existing deterministic point-cache rows were hash-verified, then fixed-start reference FPS reduced10000→1024 points. Parameters and BNbuffers remained bit-exact; zero optimizer steps. CPU runtime2.38seconds. This used the explicitly labelled reference FPS/radius/max implementations, **not native operator equivalence**. Two existing grouping reference tests passed.

## Exact blocker

The active environment is PyTorch2.14.0+cu130, Python3.12. Official [CUDA13.0 wheel index](https://data.pyg.org/whl/torch-2.14.0+cu130.html) and [CPU wheel index](https://data.pyg.org/whl/torch-2.14.0+cpu.html) both return200 but list only pyg_lib: neither torch_cluster nor torch_scatter has a compatible listed wheel. Saved inventory includes every link.

Local `/usr/bin/nvcc` isCUDA12.0; `/usr/local/cuda/bin/nvcc` isCUDA12.9. PyTorch was built forCUDA13.0. Its installed `torch.utils.cpp_extension._check_cuda_version` was independently invoked for each location with CUDA devices hidden; **both raise RuntimeError for major-version mismatch**. No source compilation, package install, torch downgrade, compiler-guard bypass, GPU initialization/allocation, lease acquisition or active-job mutation was attempted.

A CPU-only build could potentially verify CPU grouping but would not make the CUDA training fallback ready. Native radius truncation, CPU/CUDA neighbor ordering and tied FPS semantics remain unverified. It would be misleading to package the reference substitution as a faithful ready pretrained trainer.

## Reproducible remaining work

`reports/single19_pointnext_readiness_protocol.json` pins the downloaded weight, probe scripts and all evidence. It is explicitly `blocked_not_ready_not_armed`, with no launch command. Pinned download and CPU-reference probe are reproducible through the two scripts recorded there.

To continue, first provide a compatibleCUDA13.x toolkit for source builds or matching official torch2.14 native wheels, under a separate environment review after current jobs are safe. Do not change the active PyTorch installation. Then verify native FPS/radius/scatter against the reference on ties, boundaries, >32neighbors, batching and real points; reject grouping semantic drift. Only after native strict forward/gradient and independent package review should the planned lease-backed3.5GiB-cap GPU smoke be considered. Actual GPU memory and native numerical equivalence are still unmeasured.
