"""Bounded CPU raw DORA contract; deliberately not the official Blender sampler."""
import hashlib
import numpy as np

POLICIES = ('face', 'area_weighted_vertex')
FACE_BUDGET = 100000


def sample_raw_policy(vertices, faces, item, count=32768, normal_policy='face'):
    if normal_policy not in POLICIES:
        raise ValueError('Unknown normal policy')
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or f.ndim != 2
            or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer)
            or not len(f) or not isinstance(count, (int, np.integer)) or count < 1):
        raise ValueError('Invalid schema')
    if len(f) > FACE_BUDGET:
        raise ValueError('Bounded sampler face budget exceeded')
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError('Invalid geometry')
    center = (v.max(0) + v.min(0)) / 2
    extent = np.ptp(v, axis=0)
    scale = extent.max() / 2
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid extent')
    # Scale first so numerical tolerances do not discard small raw-scale models.
    tri = ((v - center) / scale)[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-15
    if not valid.any():
        raise ValueError('No nondegenerate area')
    weights = np.where(valid, area2, 0)
    fn = cross / np.maximum(area2[:, None], 1e-15)
    vn = np.zeros_like(v)
    for corner in range(3):
        np.add.at(vn, f[:, corner], np.where(valid[:, None], cross, 0))
    vn_length = np.linalg.norm(vn, axis=1)
    vn_valid = vn_length > 1e-15
    vn /= np.maximum(vn_length[:, None], 1e-15)
    normal_fallbacks = {'coarse': 0, 'sharp': 0}

    def rng_for(branch):
        seed = int.from_bytes(hashlib.sha256(
            ('single19-dora-raw-v1:' + str(item) + ':' + branch).encode()
        ).digest()[:8], 'little')
        return np.random.default_rng(seed)

    def normals(face_ids, bary, branch):
        result = fn[face_ids].copy()
        if normal_policy == 'area_weighted_vertex':
            corner_ids = f[face_ids]
            candidate = (vn[corner_ids] * bary[..., None]).sum(1)
            lengths = np.linalg.norm(candidate, axis=1)
            good = (lengths > 1e-12) & np.all(vn_valid[corner_ids] | (bary == 0), axis=1)
            result[good] = candidate[good] / lengths[good, None]
            normal_fallbacks[branch] = int((~good).sum())
        return result

    def uniform(branch):
        rng = rng_for(branch)
        ids = rng.choice(len(f), count, p=weights / weights.sum())
        u = np.sqrt(rng.random(count))
        t = rng.random(count)
        bary = np.column_stack((1-u, u*(1-t), u*t))
        xyz = (tri[ids] * bary[..., None]).sum(1)
        return np.column_stack((xyz, normals(ids, bary, branch))).astype(np.float32)

    coarse = uniform('coarse')
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    owners = np.tile(np.arange(len(f)), 3)
    edges.sort(axis=1)
    keep = edges[:, 0] != edges[:, 1]
    edges, owners = edges[keep], owners[keep]
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind='stable')
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    candidates = np.flatnonzero(counts == 2)
    a = owners[order[starts[candidates]]]
    b = owners[order[starts[candidates]+1]]
    qualified = valid[a] & valid[b] & (a != b) & ((fn[a]*fn[b]).sum(1) < np.cos(np.deg2rad(15)))
    selected = unique[candidates[qualified]]
    a, b = a[qualified], b[qualified]
    fallback = len(selected) == 0
    if fallback:
        sharp = uniform('sharp')
    else:
        rng = rng_for('sharp')
        nv = (v-center)/scale
        endpoints = nv[selected]
        lengths = np.linalg.norm(endpoints[:, 1]-endpoints[:, 0], axis=1)
        k = rng.choice(len(selected), count, p=lengths/lengths.sum())
        t = rng.random(count)
        xyz = endpoints[k, 0]*(1-t[:, None])+endpoints[k, 1]*t[:, None]
        side = np.where(rng.random(count) < .5, a[k], b[k])
        bary = ((f[side] == selected[k, 0, None]) * (1-t[:, None])
                + (f[side] == selected[k, 1, None]) * t[:, None])
        sharp = np.column_stack((xyz, normals(side, bary, 'sharp'))).astype(np.float32)
    for cloud in (coarse, sharp):
        if (not np.isfinite(cloud).all() or np.abs(cloud[:, :3]).max() > 1.00001
                or not np.allclose(np.linalg.norm(cloud[:, 3:], axis=1), 1, atol=1e-5)):
            raise ValueError('Output invariant failed')
    stats = dict(faces=len(f), vertices=len(v), degenerate_faces=int((~valid).sum()),
                 boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()),
                 sharp_manifold_edges=len(selected), sharp_fallback_uniform=fallback,
                 coincident_extra_vertices=len(v)-len(np.unique(v, axis=0)),
                 invalid_vertex_normals=int((~vn_valid).sum()), normal_fallbacks=normal_fallbacks,
                 normal_policy=normal_policy, raw_center=center.tolist(), raw_extent=extent.tolist(),
                 raw_encoder_scale=float(scale), no_mesh_repair=True)
    return coarse, sharp, stats
