"""Fast CPU renderer with fixed cameras and a shared sphere fitting all views."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np


@dataclass(frozen=True)
class PreparedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    area_normals: np.ndarray
    vertex_normals: np.ndarray


def prepare_mesh(vertices, faces, normalization="sphere", margin=1.05):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
        or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
        or faces.dtype.kind not in "iu" or faces.min() < 0
        or faces.max() >= len(vertices) or not np.isfinite(vertices).all()):
        raise ValueError("Invalid vertices/faces")
    if margin <= 1.0 or normalization not in ("sphere", "bbox"):
        raise ValueError("Require margin>1 and sphere/bbox normalization")
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    centered = vertices - center
    radius = np.linalg.norm(centered, axis=1).max() if normalization == "sphere" else np.abs(centered).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Degenerate mesh extent")
    triangles = centered[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    vertex_normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], normals)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-12)
    return PreparedMesh(np.ascontiguousarray(centered / (radius * margin)), faces,
                        np.ascontiguousarray(normals), vertex_normals)


_LIBRARY = None


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        source = Path(__file__).with_suffix(".cpp")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        build = source.parent.parent / "work" / "native_raster"
        build.mkdir(parents=True, exist_ok=True)
        target = build / f"raster_{digest}.so"
        if not target.exists():
            temporary = target.with_suffix(f".{os.getpid()}.so")
            subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                            str(source), "-o", str(temporary)], check=True, capture_output=True)
            temporary.replace(target)
        _LIBRARY = ctypes.CDLL(str(target))
        ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
        _LIBRARY.raster_normals.argtypes = [ptr(np.float64), ptr(np.int64),
            ptr(np.float64), ptr(np.float64), ctypes.c_int64, ctypes.c_int,
            ptr(np.float32), ptr(np.float32), ptr(np.uint8)]
        _LIBRARY.raster_normals.restype = ctypes.c_int
    return _LIBRARY


def render_prepared(mesh: PreparedMesh, basis, size=336):
    basis = np.asarray(basis, dtype=np.float64)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
        or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8, rtol=0)
        or not isinstance(size, (int, np.integer)) or not 8 <= size <= 4096):
        raise ValueError("Invalid orthonormal camera basis or render size")
    view = np.ascontiguousarray(mesh.vertices @ basis.T)
    fn = np.ascontiguousarray(mesh.area_normals @ basis.T)
    vn = np.ascontiguousarray(mesh.vertex_normals @ basis.T)
    flat = np.zeros((size, size, 3), dtype=np.float32)
    smooth = np.zeros_like(flat)
    mask = np.zeros((size, size), dtype=np.uint8)
    rc = _library().raster_normals(view, mesh.faces, fn, vn, len(mesh.faces), size, flat, smooth, mask)
    if rc:
        raise RuntimeError("Native normal rasterizer failed")
    return flat, smooth, mask.astype(bool)


def render_normal_pair_native(vertices, faces, basis, size=336, normalization="sphere", margin=1.05):
    return render_prepared(prepare_mesh(vertices, faces, normalization, margin), basis, size)
