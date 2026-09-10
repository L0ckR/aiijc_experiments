"""Two-pass orthographic depth observability for an existing PreparedMesh.

The result contains first and second distinct ray depths.  A depth difference
is an observability measurement; it is not material thickness.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

from .native_normal_raster import PreparedMesh


EPSILON = 1e-5
_LIBRARY = None


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        source = Path(__file__).with_suffix(".cpp")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        build = source.parent.parent / "work" / "native_layered_depth"
        build.mkdir(parents=True, exist_ok=True)
        target = build / f"layered_depth_{digest}.so"
        if not target.exists():
            temporary = target.with_suffix(f".{os.getpid()}.so")
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source), "-o", str(temporary)],
                check=True,
                capture_output=True,
            )
            temporary.replace(target)
        _LIBRARY = ctypes.CDLL(str(target))
        ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
        _LIBRARY.raster_layered_depth.argtypes = [
            ptr(np.float64), ptr(np.int64), ptr(np.float64), ctypes.c_int64,
            ctypes.c_int, ctypes.c_double, ptr(np.float64), ptr(np.float64),
            ptr(np.uint8), ptr(np.uint8),
        ]
        _LIBRARY.raster_layered_depth.restype = ctypes.c_int
    return _LIBRARY


def _validated_arrays(mesh: PreparedMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(mesh, PreparedMesh):
        raise ValueError("Expected PreparedMesh")
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    area_normals = np.asarray(mesh.area_normals)
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
        or vertices.dtype.kind not in "f" or not np.isfinite(vertices).all()
        or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
        or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)
        or area_normals.shape != (len(faces), 3) or not np.isfinite(area_normals).all()
    ):
        raise ValueError("Invalid PreparedMesh geometry")
    return (
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int64),
        np.ascontiguousarray(area_normals, dtype=np.float64),
    )


def render_prepared(
    mesh: PreparedMesh,
    basis,
    size: int = 336,
    epsilon: float = EPSILON,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``depth1, depth2, mask1, mask2`` for a canonical camera basis."""
    basis = np.asarray(basis, dtype=np.float64)
    if (
        basis.shape != (3, 3) or not np.isfinite(basis).all()
        or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8, rtol=0)
        or not isinstance(size, (int, np.integer)) or not 8 <= size <= 4096
        or not np.isfinite(epsilon) or epsilon <= 0
    ):
        raise ValueError("Invalid orthonormal camera basis, render size, or epsilon")
    vertices, faces, area_normals = _validated_arrays(mesh)
    view = np.ascontiguousarray(vertices @ basis.T)
    # Preserve raw prepared area normals; rotation only matches native_normal_raster.
    normals = np.ascontiguousarray(area_normals @ basis.T)
    depth1 = np.zeros((size, size), dtype=np.float64)
    depth2 = np.zeros_like(depth1)
    mask1 = np.zeros((size, size), dtype=np.uint8)
    mask2 = np.zeros_like(mask1)
    rc = _library().raster_layered_depth(
        view, faces, normals, len(faces), size, epsilon, depth1, depth2, mask1, mask2
    )
    if rc:
        raise RuntimeError("Native layered-depth rasterizer failed")
    return depth1, depth2, mask1.astype(bool), mask2.astype(bool)


render_layered_depth_prepared = render_prepared
