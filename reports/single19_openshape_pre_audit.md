# Independent OpenShape PointBERT pre-audit: conditional, not launch-ready

CPU-only:8 small train meshes sampled twice, one10k-point FPS fixture, strict checkpoint load without encoder forward. No full extraction, GPU, download, cache rewrite or live pipeline change. Evidence: single19_openshape_pre_audit.json/log and reproducible scripts/single19_openshape_pre_audit.py.

## Verified inputs and local implementation

- Real NPZs contain only vertices float32[N,3] and faces int32[F,3]. All8 sampled meshes are from the train1553-ID partition, face counts<50000;10000-point outputs finite float32[6,10000], neutralRGB exactly.4, repeated area sampling byte-identical despite unrelated global NumPy RNG consumption.
- Previously audited3074 exact-ID header inventory has209 meshes>1Mfaces, median62237.5,95th1.187M,99th3.275M,max7,716,438faces (d30b17bf-258a-4250-a280-01b3d8e79f0f). All compact IDs match that inventory. No largest mesh was loaded or sampled anew here.
- Checkpoint388,091,433bytes SHA b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb matches registry. torch.load(weights_only=True) and G14 strict state load succeeded on CPU. Actual trainable parameter objects total32,326,080; registry32,326,851 includes buffers. No missing/randomly initialized projection was substituted.
- Support commit70dbc29fa30520cb78b4982de671f90600c08685 is dirty exactly at openshape/pointnet_util.py. Three runtime-source hashes match the previous audit; dirty-diff SHA is recorded. Diff makes DGL optional and enables the existing Torch fallback FPS, with a trailing whitespace-only change. Pack the reviewed dirty bytes, not just the git revision. Transitive installed torch_redstone/einops versions also need pinning in the final package.

## Concrete blocking determinism issue

Current Torch FPS chooses the first index through torch.randint. On the same real10k cloud, seed42 chose7542, seed43 chose5588; full384-center indices differ. Repeating seed42 reproduces indices exactly on CPU. The NumPy area sampler being deterministic does not make the encoder input grouping deterministic. Passing a global training seed is insufficient: batch order/size or unrelated dropout RNG changes which object gets which start.

Before launch require per-item deterministic FPS starts or cached384center and384×64group indices, shared across arms and seeds. Global RNG must be unchanged by grouping; test item alone/in differently ordered batches and after unrelated torch.rand calls. Cache indices generated under a pinned canonical backend avoid assuming CPU and GPU argmax/tie behavior is bitwise identical. Do not silently switch to DGL when installed: backend choice must be explicit and recorded. Preserve384groups, radius.2 and64neighbors; test padding/index bounds and degenerate/tied coordinates. Current radius grouping selects lowest-index eligible points by sort, not nearest64 by distance; changing that is a new representation, not an optimization equivalence claim.

## Resource limits and malformed meshes

Points cache737,760,000bytes; int32 FPS indices4,721,664; group indices302,186,496; four FP32 backbone checkpoints lower bound517,229,616bytes. Together with the existing388MB input checkpoint and heads/manifests, a conservative3GB local disk reserve is ample before temporary/raw loading. Measured local free35.14GB and MemAvailable approximately53.1GB; neither number is a future GPU-memory guarantee.

Existing sampler materializes float64 tri=v[f]: largest mesh's single tri array alone555,583,536bytes, before vertices/faces, differences/cross products/areas and RNG cumulative sums. With several workers this can multiply into gigabytes. Do not extrapolate8small timings to the209large meshes. Require a single-worker bounded largest-mesh feasibility, or a chunked area sampler proven equivalent in selected faces/barycentric draws, before full caching. No silent mesh omission/zero filling. Validate finite vertices, integer faces in range, positive finite area and nonempty vertices/faces; exact3074 completeness/IDs/SHA mandatory.

At batch2 the grouping distance array2×384×10000 is30.72MB float32; index array61.44MB int64 plus sort outputs/temporaries. Stem activation2×256×64×384 is50.33MB float32 before gradients/layers. Thus3–5GiB training peak remains plausible but **unmeasured**; shared lease,>=6GiB free and actual2step<=5GiB cap must still pass. NoGPU smoke occurred here.

## Author acceptance tests before training

1. Exact1553/500/1021 disjoint IDs and originalfolds; train-only six centroid/extent statistics, positive weights and metric weights. Define raw centroid precisely (vertex mean vs surface/sample centroid) and use the same definition in both arms. Store pre-normalization scalars; do not recover scale from already normalized points.
2. Sampling/FPS independent of row order, batch composition, global RNG and arm/seed; same input/group hashes across warmup/control/candidate. All3074 finite and complete, rejected corrupted cases, bounded large-mesh memory.
3. Strict G14 weight SHA/load, actual1280 output projection, own1286→256→11 head. Per seed copy identical warmed head and original encoder states, reset loader/training RNG, exactly8warmup/3fine epochs and horizon3, no screen checkpoint choice.
4. Force BN running buffers frozen in both arms after each train() call; frozen arm weights/buffers invariant, candidate stem/first+lasttransformer/projection/head gradients finite/nonzero and updates measurable. Check/dropout modes explicitly so stochastic-mode changes do not masquerade as weight adaptation.
5. Cal-only thresholds and fixed screen predictions for both seeds/arms. Recompute total/AP/target-defectAP and pairedCI. Require meanDelta>=.30,2/2positive,noqualityAPdecline,positive mean target-defectAP and competitive absolute score against the existing exact compact SigLIP reference.

This is a conditional implementation review. Frozen fusion's failure is not a completed test of supervised standalone OpenShape, but area-sampled points still discard connectivity; no topology or score19 claim is justified. Final weights/license/provenance and independent smoke must precede any full gate.
