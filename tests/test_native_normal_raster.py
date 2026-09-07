import unittest

import numpy as np

from src.flat_smooth_raster import canonical_bases, render_normal_pair
from src.native_normal_raster import prepare_mesh, render_normal_pair_native, render_prepared


class NativeRasterTests(unittest.TestCase):
    def test_visibility_and_normals_match_reference_renderer(self):
        rng = np.random.RandomState(14)
        vertices = rng.uniform(-1, 1, (39, 3))
        faces = np.arange(39, dtype=np.int64).reshape(-1, 3)
        for basis in canonical_bases():
            ref = render_normal_pair(vertices, faces, basis, size=48)
            got = render_normal_pair_native(vertices, faces, basis, size=48, normalization="bbox")
            np.testing.assert_array_equal(ref[2], got[2])
            np.testing.assert_allclose(ref[0], got[0], atol=2e-7, rtol=0)
            np.testing.assert_allclose(ref[1], got[1], atol=2e-7, rtol=0)

    def test_sphere_fit_keeps_diagonal_view_inside_frame_and_repeats(self):
        vertices = np.array([[-1,-1,-1], [1,1,1], [1,-1,-1], [-1,1,1]], dtype=float)
        faces = np.array([[0,1,2], [0,1,3]])
        mesh = prepare_mesh(vertices, faces)
        toward = np.ones(3) / np.sqrt(3)
        right = np.cross([0,0,1], toward)
        right /= np.linalg.norm(right)
        basis = np.stack([right, np.cross(toward, right), toward])
        self.assertLess(np.abs(mesh.vertices @ basis.T).max(), 1)
        one, two = render_prepared(mesh, basis, 48), render_prepared(mesh, basis, 48)
        for a,b in zip(one, two):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
