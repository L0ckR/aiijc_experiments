# PointNeXt native runtime CPU compatibility

PASS: Python3.10 / Torch2.1.0+cu118, native torch_cluster1.6.3+pt21cu118 and torch_scatter2.1.2+pt21cu118. Strict checkpoint load matched all96 state keys (4,528,808 named parameters). Tiny native FPS, radius-neighbor and scatter-max checks passed. CUDA was hidden and remained uninitialized. Successful process took47.834seconds including Windows-backed imports.

Runtime: `/mnt/c/Users/doly2/ai_challenge_runtimes/pointnext_native_r01`; read-only `.pth` shares PAQA Torch/scatter libraries. Only this new environment received dependencies. Initial footprint was37MiB before psutil; this excludes the existing shared runtime. Main environment and PAQA were not changed.

Weights: `data/pretrained/pointnext_sm_c64/model.safetensors`, SHA256 `9379baa767b7120e55fe8a7b35228f15a57c1c8a5b392dd951bfbec41a328c7b`, pinned revision `90cdcfcb5caf9140d423eafa33902d0fcecd334a`. The MIT checkpoint is a torch-pointcloud publisher conversion of the author PointNeXt model, not an author-uploaded HF checkpoint. All six previously pinned implementation files matched byte-for-byte after copying. Native shared-object hashes are in runtime_binary_manifest.json.

Source inspection: `forward_features(...,return_intermediates=True)` exposes local node descriptors and positions; `forward_head(...,pre_logits=True)` separately yields the pooled descriptor. This enables the proposed local-vs-replicated-global controlled study, but no dataset inference or classifier was run here.

Limitations: converter metadata requests Torch>=2.5; CPU imports/strict architecture/native tiny operators on2.1 do not prove every API or GPU forward compatible. Next separately registered resource must check16 train IDs, actual full forward/local descriptors, finite outputs/repeat and memory; no GPU launch is implied by this PASS. Setup failures for missing small Python dependencies and Python3.10-incompatible hash helper are preserved. The helper fix is versioned as probe_pointnext_native_cpu_r02.py; executed r01 source remains unchanged.

Official native wheel index: https://data.pyg.org/whl/torch-2.1.0+cu118.html
Model card: https://huggingface.co/torch-pointcloud/pointnext-sm-c64.modelnet40.openpoints
Author implementation: https://github.com/guochengqian/PointNeXt
