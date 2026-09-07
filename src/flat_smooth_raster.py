"""Dependency-free orthographic flat/smooth normal renderer for diagnostics."""
from __future__ import annotations

import numpy as np


def canonical_bases() -> list[np.ndarray]:
    bases = []
    for toward, up in (
        ((1, 0, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, 0, 1)),
        ((0, 1, 0), (0, 0, 1)),
        ((0, -1, 0), (0, 0, 1)),
        ((0, 0, 1), (0, 1, 0)),
        ((0, 0, -1), (0, 1, 0)),
    ):
        toward = np.asarray(toward, dtype=np.float64)
        up = np.asarray(up, dtype=np.float64)
        right = np.cross(up, toward)
        bases.append(np.stack([right, up, toward]))
    return bases


def render_normal_pair(
    vertices: np.ndarray,
    faces: np.ndarray,
    basis: np.ndarray,
    size: int = 64,
    weld_tolerance: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render face normals and area-weighted vertex normals through one z-buffer."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    basis = np.asarray(basis, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or len(faces) == 0
        or faces.min() < 0
        or faces.max() >= len(vertices)
        or not np.isfinite(vertices).all()
        or size < 8
    ):
        raise ValueError("Invalid mesh or raster configuration")

    centered = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    halfspan = np.abs(centered).max()
    if not np.isfinite(halfspan) or halfspan <= 0:
        raise ValueError("Degenerate mesh extent")
    view = (centered / (halfspan * 1.05)) @ basis.T
    screen = np.stack(
        [(view[:, 0] + 1) * size / 2, (1 - view[:, 1]) * size / 2], axis=1
    )

    triangle_world = centered[faces]
    area_normals = np.cross(
        triangle_world[:, 1] - triangle_world[:, 0],
        triangle_world[:, 2] - triangle_world[:, 0],
    )
    vertex_normals = np.zeros_like(centered)
    if weld_tolerance is None:
        for corner in range(3):
            np.add.at(vertex_normals, faces[:, corner], area_normals)
    else:
        if weld_tolerance <= 0:
            raise ValueError("Weld tolerance must be positive")
        normalized = centered / halfspan
        keys = np.round(normalized / weld_tolerance).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        welded_normals = np.zeros((inverse.max() + 1, 3), dtype=np.float64)
        for corner in range(3):
            np.add.at(welded_normals, inverse[faces[:, corner]], area_normals)
        vertex_normals = welded_normals[inverse]
    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    vertex_normals = vertex_normals / np.maximum(lengths, 1e-12)
    vertex_normals = vertex_normals @ basis.T

    depth = np.full((size, size), -np.inf, dtype=np.float64)
    flat = np.zeros((size, size, 3), dtype=np.float32)
    smooth = np.zeros_like(flat)
    for face_index, face in enumerate(faces):
        points = screen[face]
        coordinates = view[face]
        face_normal = area_normals[face_index] @ basis.T
        normal_length = np.linalg.norm(face_normal)
        if normal_length < 1e-12:
            continue
        face_normal /= normal_length
        if face_normal[2] < 0:
            face_normal = -face_normal
        low = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(points.max(axis=0)).astype(int), size - 1)
        if np.any(high < low):
            continue
        xx, yy = np.meshgrid(
            np.arange(low[0], high[0] + 1) + 0.5,
            np.arange(low[1], high[1] + 1) + 0.5,
        )
        denominator = (
            (points[1, 1] - points[2, 1]) * (points[0, 0] - points[2, 0])
            + (points[2, 0] - points[1, 0]) * (points[0, 1] - points[2, 1])
        )
        if abs(denominator) < 1e-12:
            continue
        a = (
            (points[1, 1] - points[2, 1]) * (xx - points[2, 0])
            + (points[2, 0] - points[1, 0]) * (yy - points[2, 1])
        ) / denominator
        b = (
            (points[2, 1] - points[0, 1]) * (xx - points[2, 0])
            + (points[0, 0] - points[2, 0]) * (yy - points[2, 1])
        ) / denominator
        c = 1 - a - b
        z = a * coordinates[0, 2] + b * coordinates[1, 2] + c * coordinates[2, 2]
        selection = np.s_[low[1] : high[1] + 1, low[0] : high[0] + 1]
        update = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9) & (z > depth[selection])
        if not update.any():
            continue
        interpolated = (
            a[..., None] * vertex_normals[face[0]]
            + b[..., None] * vertex_normals[face[1]]
            + c[..., None] * vertex_normals[face[2]]
        )
        interpolated /= np.maximum(np.linalg.norm(interpolated, axis=-1, keepdims=True), 1e-12)
        interpolated[interpolated[..., 2] < 0] *= -1
        depth[selection][update] = z[update]
        flat[selection][update] = face_normal
        smooth[selection][update] = interpolated[update]
    return flat, smooth, np.isfinite(depth)


def difference_features(flat: np.ndarray, smooth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.linalg.norm(flat[mask] - smooth[mask], axis=1)
    if len(values) == 0:
        return np.zeros(5, dtype=np.float32)
    return np.asarray(
        [values.mean(), *np.quantile(values, [0.5, 0.9, 0.99]), (values > 0.25).mean()],
        dtype=np.float32,
    )
