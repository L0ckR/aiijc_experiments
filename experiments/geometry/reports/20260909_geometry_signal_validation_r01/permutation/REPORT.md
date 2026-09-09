# Legacy permutation audit

Sixteen deterministic large training meshes were selected without labels. Legacy `mesh_statistics` replayed cached stat fields to `2.84e-14`, then changed under vertex/face reorder (per-object maximum `1.50`–`3329.16`). This is face-order sensitivity of capped legacy feature computation. The separate addendum perturbs only the recomputed 487 stat-feature-family columns in saved all-data `stat_current`; it is not full raw-pipeline replay. Its assembled-vs-recomputed zero change was exactly zero. Reordered family probability maxima reached artifacts `.4652`, noisy `.2003`, lowpoly `.1746`, quality `.1398`; quality median absolute delta `.00872`.

r01 and the addendum are not bitwise repeats: their permutation code consumes the RNG differently, so their feature maxima (`3329.16` vs `4096.71`) must not be compared as a repeatability delta.
