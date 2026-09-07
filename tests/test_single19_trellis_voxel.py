import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_trellis_voxel import save_deterministic_npz, voxelize_surface


def test_thin_triangle_has_surface_voxels_and_is_repeatable():
    vertices = np.array([[-.49, -.49, 0.0], [.49, -.49, 0.0], [0.0, -.48, .002]], np.float64)
    faces = np.array([[0, 1, 2]], np.int32)
    first, first_meta = voxelize_surface(vertices, faces, normalized=True)
    second, second_meta = voxelize_surface(vertices, faces, normalized=True)
    assert np.array_equal(first, second)
    assert first_meta["triangle_coverage"] == second_meta["triangle_coverage"] == 1.0
    assert first.sum() > 0


def test_open_triangle_remains_surface_not_filled_volume():
    vertices = np.array([[-.49, -.49, 0.0], [.49, -.49, 0.0], [0.0, .49, 0.0]], np.float64)
    occupancy, meta = voxelize_surface(vertices, np.array([[0, 1, 2]], np.int32), normalized=True)
    assert meta["triangle_coverage"] == 1.0
    assert occupancy.sum() < 64 * 64 * 3
    assert occupancy[:, :, 32].sum() > 0
    assert occupancy[:, :, 20].sum() == 0


def test_boundary_triangle_is_clamped_into_valid_grid():
    vertices = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [-.5, .5, -.5]], np.float64)
    occupancy, meta = voxelize_surface(vertices, np.array([[0, 1, 2]], np.int32), normalized=True)
    assert meta["occupied_voxels"] > 0
    assert occupancy[0].sum() > 0
    # Both AABB boundary planes are represented by legal first/last cells;
    # no out-of-range coordinate can be emitted because occupancy is 64^3.
    assert occupancy[-1].sum() > 0


def test_npz_is_byte_stable(tmp_path):
    array = np.zeros((64, 64, 64), dtype=np.uint8)
    array[1, 2, 3] = 1
    first = save_deterministic_npz(tmp_path / "first.npz", occupancy=array)
    second = save_deterministic_npz(tmp_path / "second.npz", occupancy=array)
    assert first == second
    assert hashlib.sha256((tmp_path / "first.npz").read_bytes()).hexdigest() == first
