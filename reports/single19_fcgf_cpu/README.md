# FCGF bounded CPU gate

**GO for the bounded deterministic occupancy reference. NO-GO for source/native forward, pretrained inference, GPU or full-cache execution.** Eight fold2 raw AIC train meshes, 10,000 sampled XYZ each, two scale policies repeated exactly. Four unit tests passed. Audit took 4.516 s; main-process peak RSS 312.961 MiB (import-probe subprocess peak not included). No checkpoint bytes read or loaded, no GPU/Colab operations, package installation or T4 package produced.

The source/config/license pins remain in [candidate evidence](../single19_fcgf_candidate/README.md); the audit verifies every recorded metadata hash before processing. Surface points are sampled from original triangles with no repair or remeshing; input mesh arrays and files are hashed. NumPy implements floor(XYZ/.025), lexicographic unique occupied coordinates with batch column, and constant float32 Nx1 features. It uses first-occurrence representatives and inverse mappings. This reproduces the occupancy set/formula, not MinkowskiEngine row order or native sparse_quantize tie behavior. Constant features make representative choice irrelevant to occupancy input, but native output order still requires inverse-map validation.

| Policy | Occupied voxels per mesh | Mean retained fraction | Normal disagreement >15° | Max count change after half-cell shift |
|---|---:|---:|---:|---:|
| Original metric coordinates | 1,182–10,000 | 34.7025% | 17.8625% | 248 |
| Centered bbox, max extent 2 | 4,223–8,030 | 62.67625% | 8.565% | 170 |

Retention is occupied cells / sampled points, not a direct estimate of defect recall or face retention. Normal disagreement compares each point with the first representative's face normal inside its cell; normals are diagnostic only and are **not fed to FCGF**. These statistics show lost orientation/multiplicity information inside occupied voxels. Metric/bbox policy changes the physical meaning of the pretrained .025 grid. Half-cell shifts after normalization alter grid phase and occupied cell counts even though geometry is unchanged.

Thin-surface fixture: layers z=.001 and .009 merge into one cell at grid .025; z=.026 survives separately. Negative near-zero coordinates floor into a negative cell; translating a ±.001 pair by .002 merges it. Unlike the PointMamba conversion, FCGF has **no near-origin radius deletion**. Two metric sampled points lie within .025 of the origin; they remain represented through their occupied cells. Collision can still remove multiplicity. Bbox policy had zero points in that origin ball on this sample. Open boundaries/intersections/noise are present in the inherited train manifest, but preserving raw triangles does not guarantee preserving their evidence in voxel occupancy.

The exact legacy source fails to import under the local Python because `future_fstrings` encoding is unavailable. A second CPU subprocess strips only that first-line encoding cookie and fails immediately with `ModuleNotFoundError: MinkowskiEngine`, before model construction. MinkowskiEngine, WarpConvNet, torch_scatter and open3d are absent by module discovery. Missing open3d is a demo/viz issue; missing MinkowskiEngine is directly fatal to the legacy model. Current WarpConvNet is an alternative implementation requiring its own dependency/license/sm75 and spatial kernel-conversion parity checks, not an automatic backend swap. Neither source forward nor native quantization was executed.

Candidate analytical memory remains unchanged: source-derived ~8.76M parameters and .1305 GiB FP32 weights/grad/two-moment storage, with 9.766 MiB per hypothetical 10k×256 FP32 activation. These are not measured T4 peaks and omit sparse coordinate maps and workspace. No attention/SDPA/FlashAttention is involved. All eight occupancy results meet a ≤10k initial active-voxel budget by construction, which does not bound decoder active support or total memory.

Reproduce from repository root:

```bash
.venv/bin/python -m unittest discover -s tests -p test_single19_fcgf_cpu.py
.venv/bin/python scripts/single19_fcgf_cpu_audit.py
```

Tests cover thin surfaces, near-origin behavior, negative floor/translation, deterministic output, inverse mapping, permutation-invariant occupancy sets, finite/int32 input limits and bbox scaling. Audit includes per-mesh hashes, label provenance and exact import errors. The scope remains eight bounded train meshes; no classification score or >19 local claim follows. Before any separately authorized pretrained experiment, choose and validate a native backend, retain a fixed grid/normalization policy, verify checkpoint config/key compatibility, and measure repeatability/forward/backward memory.
