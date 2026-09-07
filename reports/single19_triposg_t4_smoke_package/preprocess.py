"""Raw-mesh, deterministic surface input preparation for the TripoSG CPU gate."""
from __future__ import annotations
import hashlib
import numpy as np

POINTS = 204800
TOKENS = 2048


def item_seed(item: str) -> int:
    return int.from_bytes(hashlib.sha256(("single19-triposg-v1:" + item).encode()).digest()[:8], "little")


def sample_raw_surface(vertices, faces, item: str, count: int = POINTS):
    v = np.asarray(vertices, dtype=np.float64); f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all(): raise ValueError("finite Nx3 vertices required")
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer): raise ValueError("integer Mx3 faces required")
    if len(f) == 0 or ((f < 0) | (f >= len(v))).any(): raise ValueError("invalid faces")
    lo, hi = v.min(0), v.max(0); extent = hi - lo; scale = float(extent.max())
    if scale <= 0: raise ValueError("zero extent")
    # Raw-domain adapter: center and longest-side scale only. No weld, fill, or repair.
    vn = (v - (lo + hi) / 2) / (scale / 2)
    tri = vn[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-14
    if not valid.any(): raise ValueError("no nondegenerate faces")
    tri, cross, area2 = tri[valid], cross[valid], area2[valid]
    rng = np.random.default_rng(item_seed(item)); selected = rng.choice(len(tri), count, replace=True, p=area2 / area2.sum())
    r1, r2 = rng.random(count), rng.random(count); swap = r1 + r2 > 1; r1[swap] = 1-r1[swap]; r2[swap] = 1-r2[swap]
    chosen = tri[selected]; points = chosen[:, 0] + r1[:, None]*(chosen[:, 1]-chosen[:, 0]) + r2[:, None]*(chosen[:, 2]-chosen[:, 0])
    normals = cross[selected] / area2[selected, None]
    x = np.concatenate([points, normals], axis=1).astype(np.float32)
    # Exact upstream pre-FPS candidate choice; native torch_cluster.fps is deliberately not substituted.
    candidates = rng.choice(count, TOKENS*4, replace=False).astype(np.int64)
    return x, candidates, {"raw_faces": int(len(f)), "nondegenerate_faces": int(valid.sum()), "raw_bbox_extent": extent.tolist(), "raw_bbox_center": ((lo+hi)/2).tolist(), "normalization": "raw_aabb_center_longest_side_to[-1,1]", "no_repair": True}
