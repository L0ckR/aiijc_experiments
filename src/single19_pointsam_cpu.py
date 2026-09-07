"""Bounded CPU Point-SAM adapter and explicitly non-native grouping reference."""
import hashlib
import numpy as np

FACE_BUDGET = 100000


def raw_points(vertices, faces, item, count=10000):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or f.ndim != 2
            or f.shape[1] != 3 or not len(f) or not np.issubdtype(f.dtype, np.integer)
            or not isinstance(count, (int, np.integer)) or count < 1):
        raise ValueError('Invalid schema')
    if len(f) > FACE_BUDGET:
        raise ValueError('Bounded face budget exceeded')
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError('Invalid geometry')
    bbox_center = (v.max(0) + v.min(0))/2
    raw_extent = np.ptp(v, axis=0)
    bbox_scale = raw_extent.max()/2
    if not np.isfinite(bbox_scale) or bbox_scale <= 0:
        raise ValueError('Invalid extent')
    tri = ((v-bbox_center)/bbox_scale)[f]
    weights = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    valid = weights > 1e-15
    weights[~valid] = 0
    if not valid.any():
        raise ValueError('No nondegenerate area')
    seed = int.from_bytes(hashlib.sha256(('single19-point-sam-raw-v1:'+str(item)).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(f), count, p=weights/weights.sum())
    u = np.sqrt(rng.random(count))
    t = rng.random(count)
    points = (1-u[:, None])*tri[ids, 0] + (u*(1-t))[:, None]*tri[ids, 1] + (u*t)[:, None]*tri[ids, 2]
    sample_center = points.mean(0)
    points -= sample_center
    radius = np.linalg.norm(points, axis=1).max()
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError('Zero sampled radius')
    xyz = (points/radius).astype(np.float32)
    rgb = np.full_like(xyz, 0.4)
    stats = dict(faces=len(f), vertices=len(v), degenerate_faces=int((~valid).sum()),
                 raw_bbox_center=bbox_center.tolist(), raw_extent=raw_extent.tolist(),
                 raw_sample_mean=(sample_center*bbox_scale+bbox_center).tolist(),
                 raw_sample_radius=float(radius*bbox_scale), rgb_policy='constant 0.4, not normals',
                 native_equivalence=False, no_mesh_repair=True)
    return xyz, rgb, stats


def reference_fps(xyz, count):
    """Fixed start0 / first-index ties in FP32. Native CUDA tie equivalence unverified."""
    points = np.asarray(xyz, dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not 0 < count <= len(points)):
        raise ValueError('Invalid FPS inputs')
    indices = np.empty(count, dtype=np.int64)
    minimum = np.full(len(points), np.inf, dtype=np.float32)
    current = 0
    for i in range(count):
        indices[i] = current
        d = np.sum((points-points[current])**2, axis=1)
        minimum = np.minimum(minimum, d)
        current = int(np.argmax(minimum))
    return indices


def source_grouping(xyz, rgb, groups, neighbors, source_path):
    """Execute pinned KNNGrouper unchanged, replacing missing native FPS only.

    This validates source CPU KNN/group features, NOT native FPS equivalence.
    """
    import ast
    from pathlib import Path
    import torch
    from torch import nn
    if groups > len(xyz) or neighbors > len(xyz) or groups < 1 or neighbors < 1:
        raise ValueError('Invalid grouping sizes')
    tree = ast.parse(Path(source_path).read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in ('knn_points', 'KNNGrouper')]
    if len(selected) != 2:
        raise ValueError('Pinned source schema changed')

    def cpu_fps(points, count):
        return torch.from_numpy(np.stack([reference_fps(p.numpy(), count) for p in points]))

    def batch_index_select(points, idx, dim):
        assert dim == 1
        return points.gather(1, idx[..., None].expand(-1, -1, points.shape[-1]))

    namespace = dict(torch=torch, nn=nn, sample_farthest_points=cpu_fps,
                     batch_index_select=batch_index_select)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), 'exec'), namespace)
    grouper = namespace['KNNGrouper'](groups, neighbors)
    return grouper(torch.from_numpy(np.asarray(xyz, dtype=np.float32))[None],
                   torch.from_numpy(np.asarray(rgb, dtype=np.float32))[None])
