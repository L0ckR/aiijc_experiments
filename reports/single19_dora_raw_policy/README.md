# DORA raw sampler policy: GO for the bounded CPU contract

**GO** for `raw-v1` on schema-valid raw triangle meshes with **at most 100,000 faces** and nonzero finite extent/nondegenerate area. Select **face normals** and shared-index **>15° dihedral edges**, with a recorded independent uniform fallback when no edges qualify. This is a sampler-contract decision only. **NO-GO for a pretrained DORA run or full-dataset cache**: official sampler equivalence, native FPS, checkpoint compatibility and GPU memory remain unvalidated; larger meshes are explicitly rejected.

No remeshing, welding, winding correction, checkpoint access or GPU use occurred. Coordinates and raw topology remain unmodified; normalized encoder points accompany original bounding-box center, extents and scale. Only near-zero-area faces (normalized cross-product magnitude <=1e-15) have zero surface sampling probability; all original arrays remain intact and the exclusion count is recorded (128 faces across this audit). This is preservation of geometry, not a guarantee that a finite point sample captures every defect.

## Comparison and coverage

32 original train NPZs, all fold2; 1,310–99,999 faces. Selection was fixed from the prior successful 70-object bounded topology pool: include all open/intersection/noisy positives, then the previous eight sampler objects, then largest eligible objects until 32. No validation/test meshes or performance labels were used for model selection. The class labels below identify audited cases, not geometric verification or predictive performance; labels overlap.

| Cases | Objects | Sharp fallback | Mean face/vertex coarse normal angle |
|---|---:|---:|---:|
| open | 7 | 0 | 11.67° |
| intersection | 2 | 0 | 10.31° |
| noisy | 13 | 0 | 4.17° |

19 objects had boundary edges, 4 nonmanifold edge groups, and 13 coincident duplicate vertices. Two of 32 had no qualifying sharp edges. They received an independent, deterministic area-weighted uniform sharp branch. Both policies produced `[32768,6]` float32 XYZ+normal per branch for every object, all finite with maximum unit-normal error **5.96e-8**. All 64 policy/object combinations were repeated after perturbing global NumPy RNG: outputs were bitwise equal and raw vertex/face bytes unchanged. Output hashes and original NPZ hashes are in `audit.json`. This measures repeatability in this CPU/NumPy environment, not cross-version/platform bitwise portability.

Both policies use exactly the same sampled XYZ, face choices and incident-side coin flips. Across objects, the mean normal difference was **8.62° coarse / 24.95° sharp**; on average **17.94% / 53.38%** of coarse/sharp sample normals differed by >15°. Area-weighted vertex normals needed eight deterministic sampled-normal fallbacks to the selected face normal. Cancellation is also tested explicitly with oppositely wound coincident triangles.

Select face normals because they preserve each sampled face's winding and discontinuities at creases without smoothing over adjacent defective faces. Vertex normals are a numerically valid experimental alternative, but their measurable smoothing is not evidence of improved pretrained alignment or classification. The comparison establishes geometry/numerics, not model accuracy.

## Exact raw-v1 policy

- Uniform branch: triangle probability proportional to area; square-root barycentric sampling. Original face winding determines face normals.
- Sharp branch: lexicographically grouped **original vertex-index** edges; only exactly two distinct incident, nondegenerate faces; oriented normal angle >15°; edge probability proportional to length; uniform position along edge. Face policy selects either actual incident face normal with probability 1/2.
- Boundary and nonmanifold edges are counted and excluded from the dihedral branch because a two-face angle is undefined. Their incident surfaces remain eligible for uniform sampling. Coincident vertices stay distinct; geometric intersections and disconnected seams are not welded or reconstructed. This does not force explicit boundary/intersection point coverage.
- Alternative vertex policy sums incident triangle cross products (area weighting), normalizes each vertex, then interpolates and renormalizes at the identical sampled point. An invalid contributing vertex or a cancelling interpolated normal triggers the selected incident face normal, counted per branch. No orientation repair occurs.
- Separate local RNG streams are keyed by SHA256 of policy-version prefix, item ID and branch. Fallback uses the sharp stream, independent of the uniform branch, global RNG and model seed. Policy is absent from the seed to permit paired comparisons.
- Invalid schema/index/nonfinite input, all-degenerate area, invalid extent or >100,000 faces fail closed. No silent repair/downsampling is attempted.

## CPU cost and tests

128 calls (32 objects × two policies × two repeats) plus loading/hash/audit work took **23.19 s**; shared-process high-water RSS **291.88 MiB**. First-call totals were **5.36 s face / 5.83 s vertex**; medians **0.159 / 0.160 s**, maxima **0.700 / 0.680 s**. RSS is the common process high-water mark, not independent per-policy incremental memory. These numbers do not extrapolate to the dataset's multi-million-face meshes.

Eight DORA unit tests passed (five new policy tests plus three previous sampler tests), covering open fallback, global-RNG independence, unchanged raw arrays, scale normalization, a sharp crease and paired XYZ, opposite winding cancellation, nonmanifold edges, unwelded coincident seams, schema/degenerate/budget rejection and finite/unit normals.

Reproduce from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_single19_dora*.py'
.venv/bin/python scripts/single19_dora_raw_policy_audit.py
```

Implementation: `src/single19_dora_raw_policy.py`; audit: `scripts/single19_dora_raw_policy_audit.py`; tests: `tests/test_single19_dora_raw_policy.py`. Existing eight-object prototype remains untouched. Prior model/readiness constraints remain in `reports/single19_dora_readiness.md` and `reports/single19_dora_sampler/README.md`. No pretrained-model execution is authorized or implied by this decision.
