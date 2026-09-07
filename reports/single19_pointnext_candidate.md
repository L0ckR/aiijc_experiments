# One licensed fallback: PointNeXt-S C64, converted ModelNet40 checkpoint

Select exactly **torch-pointcloud/pointnext-sm-c64.modelnet40.openpoints**. Its checkpoint model card explicitly declares **MIT** and identifies conversion from guochengqian/PointNeXt/OpenPoints. This is a publisher's documented conversion, not an original-author HF release. The suggested original-author guochengqian/pointnext endpoint returned401, so it is not being represented as a verified public checkpoint. [Published weight card](https://huggingface.co/torch-pointcloud/pointnext-sm-c64.modelnet40.openpoints), [original author repository](https://github.com/guochengqian/PointNeXt).

Pinned revision90cdcfcb5caf9140d423eafa33902d0fcecd334a, model.safetensors18,172,424bytes, official Hub LFS SHA2569379baa767b7120e55fe8a7b35228f15a57c1c8a5b392dd951bfbec41a328c7b. The weight card and model metadata were downloaded and pinned; tensor data was not. Source provenance is additionally pinned by SHA256 of the already installed torch-pointcloud0.0.1 implementation. No new package installation. Exact metadata/source identity: reports/single19_pointnext_candidate.json.

## Why this is a new causal gate

PointNeXt uses hierarchical radius neighborhoods and relative-position features, unlike OpenShape's global semantic alignment and DGCNN's learned dynamic kNN graphs. It is pretrained directly for ModelNet40 shape classification. This particular small configuration has zero extra inverted-residual blocks per stage; do not advertise the larger-family block counts. It is4.53M parameters, not a larger foundation model, but its locality and supervised geometric training offer a distinct hypothesis. Repository search found no PointNeXt frozen cache or pretrained fine-tuning result. Existing DGCNN pretrained512point failure, MeshNet scratch failure, and Mamba3D stem cache do not test this encoder.

Its1024-point input may miss tiny holes/intersections and has no mesh connectivity. That limitation remains; larger point count cannot be silently substituted to make the gate look stronger. No evidence predicts19. The point is one inexpensive, licensed, causal comparison before more expensive scale experiments.

## Completed CPU feasibility and remaining engineering gap

Installed source prescribes fixed-start1024point FPS, XYZ features, stem64, stages128/256/512/1024, per-stage downsample.5, radius schedule.15/.225/.3375/.50625/.759375,32neighbors and1024D final feature. Its actual forward_features returns node/position/batch tuples; obtaining embeddings requires forward_head(...,pre_logits=True), including global set abstraction and pooling. Blindly following the abbreviated card feature example would be wrong for the installed implementation.

Native forward failed because torch_cluster and torch_scatter are missing. A bounded explicit CPU reference FPS/ball-query/max-pool substitution then produced2×1024 features from2×1024 XYZ points, with finite nonzero stem and input gradients in1.68seconds. Two grouping boundary/determinism tests pass. This uses untrained weights and is **not** checkpoint numerical equivalence. Reference ball-query truncation and native CPU/CUDA ties require verification before a training package is ready. Evidence: single19_pointnext_cpu.json, single19_pointnext_tests.log, reproducible scripts/single19_pointnext_cpu_probe.py. No native dependencies installed or live sources changed.

Weights+gradients+Adam for4.53M parameters total about.067GiB before activations; suggest future batch4/accum4, cap3.5GiB and free4.5GiB shared lease. Actual GPU peak remains unmeasured. Four float32 checkpoints are under80MB; reuse existing sampled-point cache and store deterministic1024 indices≈12.6MB. Drive remains quota-limited, but this is far smaller than Uni3D.

## Fixed compact plan only

After separately verifying the safetensors bytes and strict local state match, preserve the pretrained1024-feature encoder and replace only the40-class classifier. Feed normalized XYZ sampled from the existing point cache, plus the same original six centroid/extent scalars to one1024+6→256→11 head. No normal/RGB channels or second model. Exact1553fold2train/500fold1cal/1021screen, seeds42/43; all scalers/loss weights fittrain only.

Eight-epoch shared own-head warmup, then matched frozen versus all-active-encoder3epochs/horizon3. Both start from the same warmed head, same weights, batches and fixed FPS. Keep encoder.eval() in both arms to hold BNbuffers and FPS deterministic; gradients still flow in the adapted arm. MetricBCE, encoderlr1e-5/head5e-5, fixedepoch, no augmentation sweep. Cal-only thresholds, saved NPZ IDs/probabilities/AP and pairedCI. Predeclare advancement≥.30 mean score delta, both seedspositive, qualityAP nondecreasing, targetdefectAP positive and absolute mean score≥13.47 before full-fold investment.

The execution package must first pass native grouping equivalence, strict pretrained load and independent review. Future two-step smoke uses shared reports/single19_gpu_start.lease, fresh output, memory cap and actual stem/last/head updates; only then any bounded full run. No weights download, GPU/Colab allocation, full training or watcher was started here.
