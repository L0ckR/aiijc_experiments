"""Deterministic CPU triangle-surface voxels for the bounded TRELLIS gate.

The pinned TRELLIS toolkit calls Open3D's
``create_from_triangle_mesh_within_bounds`` at resolution 64.  This module
keeps its observable contract (surface cells only, cube [-.5, .5]^3 and the
same boundary clamp), but uses a small NumPy triangle--AABB SAT implementation
so the feasibility experiment has no Open3D or GPU dependency.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

RESOLUTION = 64
LOW, HIGH = -0.5, 0.5
BOUNDARY_EPSILON = 1e-6


def normalize_bbox(vertices: np.ndarray) -> np.ndarray:
    """Center a raw mesh on its AABB and fit its longest side into [-.5, .5].

    This is a coordinate transform only: faces are neither removed nor
    repaired.  Non-finite or zero-extent meshes are rejected rather than
    silently altered.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("vertices must be finite Nx3")
    lo, hi = v.min(axis=0), v.max(axis=0)
    scale = float((hi - lo).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("mesh has zero bounding-box extent")
    # TRELLIS clamps its already-normalized mesh before Open3D voxelization.
    return np.clip((v - (lo + hi) / 2.0) / scale, LOW + BOUNDARY_EPSILON,
                   HIGH - BOUNDARY_EPSILON)


def _triangle_boxes_intersect(tri: np.ndarray, centers: np.ndarray, half: float) -> np.ndarray:
    """Vectorized separating-axis test for one triangle and many cube AABBs."""
    shifted = tri[None, :, :] - centers[:, None, :]
    edges = np.stack((shifted[:, 1] - shifted[:, 0], shifted[:, 2] - shifted[:, 1],
                      shifted[:, 0] - shifted[:, 2]), axis=1)
    # Box coordinate axes: triangle projected bounds must overlap [-half, half].
    axis_ok = (shifted.min(axis=1) <= half).all(axis=1) & (shifted.max(axis=1) >= -half).all(axis=1)
    # Triangle plane is an SAT axis.
    normal = np.cross(edges[:, 0], edges[:, 1])
    plane_ok = np.abs((normal * shifted[:, 0]).sum(axis=1)) <= half * np.abs(normal).sum(axis=1) + 1e-12
    ok = axis_ok & plane_ok
    # Cross products of every triangle edge with each box axis are the remaining 9 axes.
    for edge in edges.transpose(1, 0, 2):
        for dim in range(3):
            axis = np.zeros_like(edge)
            axis[:, (dim + 1) % 3] = -edge[:, (dim + 2) % 3]
            axis[:, (dim + 2) % 3] = edge[:, (dim + 1) % 3]
            projection = (shifted * axis[:, None, :]).sum(axis=2)
            radius = half * np.abs(axis).sum(axis=1)
            ok &= (projection.min(axis=1) <= radius + 1e-12) & (projection.max(axis=1) >= -radius - 1e-12)
    return ok


def voxelize_surface(vertices: np.ndarray, faces: np.ndarray, resolution: int = RESOLUTION,
                      normalized: bool = False, candidate_batch: int = 65536) -> tuple[np.ndarray, dict]:
    """Return binary triangle-surface occupancy and auditable coverage metadata."""
    if resolution != 64:
        raise ValueError("the pinned SparseStructure encoder gate is fixed at 64^3")
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer):
        raise ValueError("faces must be an integer Mx3 array")
    if ((f < 0) | (f >= len(v))).any():
        raise ValueError("faces contain invalid vertex indices")
    if not len(f):
        raise ValueError("mesh has no faces")
    v = np.clip(v, LOW + BOUNDARY_EPSILON, HIGH - BOUNDARY_EPSILON) if normalized else normalize_bbox(v)
    triangles = v[f]
    # Degenerate source faces are retained for auditing but cannot have a triangle surface.
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    nondegenerate = area2 > 1e-14
    occupied = np.zeros((resolution, resolution, resolution), dtype=np.uint8)
    touched = np.zeros(len(f), dtype=bool)
    step, half = 1.0 / resolution, 0.5 / resolution
    for face_index in np.flatnonzero(nondegenerate):
        tri = triangles[face_index]
        start = np.maximum(np.floor((tri.min(axis=0) - LOW) * resolution).astype(np.int64) - 1, 0)
        stop = np.minimum(np.floor((tri.max(axis=0) - LOW) * resolution).astype(np.int64) + 1, resolution - 1)
        grid = np.stack(np.meshgrid(np.arange(start[0], stop[0] + 1), np.arange(start[1], stop[1] + 1),
                                    np.arange(start[2], stop[2] + 1), indexing="ij"), axis=-1).reshape(-1, 3)
        for offset in range(0, len(grid), candidate_batch):
            cells = grid[offset:offset + candidate_batch]
            centers = LOW + (cells + 0.5) * step
            hit = _triangle_boxes_intersect(tri, centers, half)
            if hit.any():
                selected = cells[hit]
                occupied[selected[:, 0], selected[:, 1], selected[:, 2]] = 1
                touched[face_index] = True
    meta = {
        "resolution": resolution,
        "surface_only": True,
        "faces": int(len(f)),
        "nondegenerate_faces": int(nondegenerate.sum()),
        "degenerate_faces": int((~nondegenerate).sum()),
        "covered_nondegenerate_faces": int(touched.sum()),
        "triangle_coverage": float(touched.sum() / max(int(nondegenerate.sum()), 1)),
        "occupied_voxels": int(occupied.sum()),
        "occupancy_fraction": float(occupied.mean()),
        "normalization": "input_clamp" if normalized else "aabb_center_longest_extent",
    }
    return occupied, meta


def array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    return hashlib.sha256(a.tobytes()).hexdigest()


def save_deterministic_npz(path: str | Path, **arrays: np.ndarray) -> str:
    """Write a byte-stable NPZ (normal np.savez timestamps are not stable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return hashlib.sha256(path.read_bytes()).hexdigest()
