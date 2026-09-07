"""v2 statistical mesh descriptors: global-area local covariance only.

Legacy ``src.stat_features`` remains the cache-replay authority.  v2 reuses its
non-local triangle descriptors verbatim and replaces only ``local_*`` values
with samples drawn over every valid non-degenerate face by normalized area.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

from src.stat_features import distribution, mesh_statistics as legacy_mesh_statistics


@dataclass(frozen=True)
class SurfaceSample:
    points: np.ndarray
    filtered_face_indices: np.ndarray
    barycentric: np.ndarray
    double_area: np.ndarray


def _normalized_valid_faces(vertices, faces):
    """Mirror legacy validation/normalization, retaining all valid faces."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError('Expected vertices Nx3 and triangular faces Mx3')
    finite = np.isfinite(v).all(1)
    integer = np.isfinite(f).all(1) & (f == np.floor(f)).all(1)
    valid = integer & (f >= 0).all(1) & (f < len(v)).all(1)
    filtered = f[valid].astype(np.int64)
    filtered = filtered[finite[filtered].all(1)]
    if not finite.any() or not len(filtered):
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=np.int64)
    lo = v[finite].min(0)
    scale = max(float(np.ptp(v[finite], axis=0).max()), 1e-12)
    return (v - lo) / scale, filtered


def _double_areas_chunked(vertices: np.ndarray, faces: np.ndarray, chunk_size: int = 65536) -> np.ndarray:
    """Compute all face double-areas without materializing an M×3×3 array."""
    areas = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), chunk_size):
        stop = min(start + chunk_size, len(faces))
        tri = vertices[faces[start:stop]]
        areas[start:stop] = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return areas


def sample_global_area_surface(vertices, faces, seed: int = 42, n_points: int = 4096) -> SurfaceSample:
    """Sample normalized surface points from all valid faces with probability ∝ area.

    ``filtered_face_indices`` indexes the finite/index-valid face list after the
    legacy validation rules, enabling distribution and barycentric tests.
    """
    if n_points <= 0:
        raise ValueError('n_points must be positive')
    v, f = _normalized_valid_faces(vertices, faces)
    if not len(f):
        raise ValueError('No index-valid finite faces')
    da = _double_areas_chunked(v, f)
    good = da > 1e-12
    if not good.any():
        raise ValueError('No non-degenerate faces')
    good_indices = np.flatnonzero(good)
    weights = da[good]
    rng = np.random.default_rng(seed)
    chosen_compact = rng.choice(len(good_indices), n_points, p=weights / weights.sum())
    chosen = good_indices[chosen_compact]
    uv = rng.random((n_points, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    barycentric = np.column_stack([1 - uv.sum(1), uv]).astype(np.float64)
    tri = v[f[chosen]]
    points = (barycentric[:, :, None] * tri).sum(1)
    return SurfaceSample(points=points, filtered_face_indices=chosen, barycentric=barycentric, double_area=da)


def _local_covariance_features(points: np.ndarray) -> dict[str, float]:
    tree = cKDTree(points)
    distance, indices = tree.query(points[:1024], k=64, workers=1)
    out: dict[str, float] = {}
    for k in (8, 24, 64):
        local = points[indices[:, :k]]
        local = local - local.mean(1, keepdims=True)
        eig = np.maximum(np.linalg.eigvalsh(np.einsum('nki,nkj->nij', local, local) / k), 0)
        a, b, c = eig[:, 2], eig[:, 1], eig[:, 0]
        total = np.maximum(eig.sum(1), 1e-16)
        a = np.maximum(a, 1e-16)
        probabilities = eig / total[:, None]
        features = {
            'variation': c / total,
            'linearity': (a - b) / a,
            'planarity': (b - c) / a,
            'sphericity': c / a,
            'entropy': -(probabilities * np.log(np.maximum(probabilities, 1e-16))).sum(1),
            'roughness': np.sqrt(c),
            'radius': distance[:, k - 1],
        }
        for name, values in features.items():
            out.update(distribution(values, f'local_k{k}_{name}'))
    return out


def mesh_statistics_v2(vertices, faces, seed: int = 42) -> dict[str, float]:
    """Legacy non-local descriptors plus global-area local covariance descriptors."""
    legacy = legacy_mesh_statistics(vertices, faces, seed=seed)
    try:
        sampled = sample_global_area_surface(vertices, faces, seed=seed, n_points=4096)
    except ValueError:
        return legacy
    # Every non-local key comes from the unmodified legacy implementation.
    result = {key: value for key, value in legacy.items() if not key.startswith('local_')}
    result.update(_local_covariance_features(sampled.points))
    assert np.isfinite(np.fromiter(result.values(), dtype=float)).all()
    return result
