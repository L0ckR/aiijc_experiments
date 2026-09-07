# PointMamba bounded CPU gate

**GO for the bounded CPU reference adapter. NO-GO for native pretrained/GPU/full-cache execution.** Eight raw AIC fold2 train meshes from the prior Point-SAM manifest, including open/intersection/noisy cases, passed 32 policy combinations with exact repeated output hashes. Runtime 14.783 s, process peak RSS 576.059 MiB. Four unittest tests passed. No GPU, checkpoint execution, new weight reads, mesh repair, remeshing or Colab changes.

The reference samples 4,096 surface XYZ points from unchanged original triangles, then fixed-first FPS selects 2,048, another FPS chooses 128 centers, stable distance-order KNN selects 32 neighbors. Pinned converted Hilbert code serializes .02-grid centers in two orientations into 256 tokens. The grid affects order only; it does not discard/average mesh points. Two policies compare original metric scale versus centered bbox max extent two, with and without converted near-origin radius sqrt(.001). RGB/normals are not model input.

Metric filtering removed eight sampled points on one of eight objects (mean one per object), changing that object's adapter hash; bbox filtering removed none. Maximum Hilbert depth was 14 metric and seven bbox. The synthetic translation test shows that the near-origin deletion depends on coordinate origin, not object geometry alone. Do not silently treat real raw mesh points as ScanObjectNN padding. Normalization and omission of deletion are proposed AIC adaptations, not faithful author preprocessing defaults.

The helper is pinned from the conversion source recorded in [candidate evidence](../single19_pointmamba_candidate/README.md). NumPy FPS/KNN are independent CPU references: fixed-first start, explicit unique-index selection and stable ties. Upstream/conversion use native grouping and unstable default argsort for ties; CPU repetition does not establish CUDA tie-order equality, model output equality, or backward correctness. Neither published weight SHA nor original-to-converted checkpoint equivalence has been independently checked. There is shared Point-BERT/MAE patch code and Pointcept Hilbert source ancestry despite a distinct SSM backbone; this is not a wholly independent code family.

`mamba_ssm`, `causal_conv1d`, `torch_scatter`, `torch_cluster`, and `knn_cuda` are absent locally. `torch_pointcloud` and `torch_geometric` presence is only module discovery, not a successful model import. Native selective scan/FPS/KNN and the exact conversion mapping remain blockers. The source checkpoint's classifier is 15-way ScanObjectNN and cannot be used as AIC output unchanged.

T4 analytical parameter-sized FP32 Adam lower bound is 0.1832 GiB for 12.294M floating elements; a 128×32×512 FP32 patch activation is 8 MiB. These exclude saved activations, selective-scan workspace, gradients of intermediate tensors and the allocator; no actual T4 peak was measured. A future batch1 smoke peak under 8 GiB with native forward/backward is an acceptance criterion, not a promised result. Mamba has no N² attention matrix and requires no FlashAttention/SDPA swap. BF16 support is not assumed.

Reproduce from repository root:

```bash
.venv/bin/python -m unittest discover -s tests -p test_single19_pointmamba_cpu.py
.venv/bin/python scripts/single19_pointmamba_cpu_audit.py
```

Tests cover invalid/insufficient input, FPS ties, origin deletion and translation, RNG-independent repeats and order permutations. Audit includes untouched raw-array hashes, per-variant hashes, dependency map and source checksums. Tests and audit execute only CPU tensor/Hilbert operations, not the pretrained encoder. No >19 local claim is supported.
