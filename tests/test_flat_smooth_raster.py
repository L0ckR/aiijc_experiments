import numpy as np

from src.flat_smooth_raster import difference_features, render_normal_pair


def test_single_triangle_flat_and_smooth_match():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]], dtype=int)
    flat, smooth, mask = render_normal_pair(vertices, faces, np.eye(3), 32)
    assert mask.any()
    assert difference_features(flat, smooth, mask)[0] < 1e-6


def test_bent_surface_has_flat_smooth_difference():
    vertices = np.array(
        [[-1, -1, 0], [0, -1, 0], [0, 1, 0], [-1, 1, 0], [1, -1, 1], [1, 1, 1]],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=int)
    flat, smooth, mask = render_normal_pair(vertices, faces, np.eye(3), 32)
    assert mask.any()
    assert difference_features(flat, smooth, mask)[0] > 0.01


def test_welding_recovers_smoothing_across_duplicated_seam_vertices():
    vertices = np.array(
        [[-1, -1, 0], [0, -1, 0], [0, 1, 0], [-1, 1, 0], [0, -1, 0], [1, -1, 1], [1, 1, 1], [0, 1, 0]],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=int)
    flat_raw, smooth_raw, mask_raw = render_normal_pair(vertices, faces, np.eye(3), 32)
    flat_welded, smooth_welded, mask_welded = render_normal_pair(
        vertices, faces, np.eye(3), 32, weld_tolerance=1e-6
    )
    raw = difference_features(flat_raw, smooth_raw, mask_raw)[0]
    welded = difference_features(flat_welded, smooth_welded, mask_welded)[0]
    assert welded > raw + 0.01
