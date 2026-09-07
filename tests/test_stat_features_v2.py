import unittest
import numpy as np

from src.stat_features import mesh_statistics
from src.stat_features_v2 import mesh_statistics_v2, sample_global_area_surface


class StatFeaturesV2Test(unittest.TestCase):
    @staticmethod
    def tetra():
        return (np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]))

    def test_small_mesh_local_is_close_and_nonlocal_exact(self):
        v=np.array([[.123,.2,.3],[1.7,.03,.8],[.2,1.4,.5],[.1,.7,1.9]])
        f=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        old=mesh_statistics(v,f,seed=42);new=mesh_statistics_v2(v,f,seed=42)
        self.assertEqual({k:x for k,x in old.items() if not k.startswith('local_')},{k:x for k,x in new.items() if not k.startswith('local_')})
        np.testing.assert_allclose([old[k] for k in old if k.startswith('local_')],[new[k] for k in new if k.startswith('local_')],atol=1e-7,rtol=1e-7)

    def test_nonlocal_features_are_bitexact_on_large_mesh(self):
        v, f = self.tetra()
        faces = np.tile(f, (15001, 1))  # > 50k legacy face-cap path
        legacy = mesh_statistics(v, faces, seed=42)
        current = mesh_statistics_v2(v, faces, seed=42)
        self.assertEqual({k: x for k, x in current.items() if not k.startswith('local_')},
                         {k: x for k, x in legacy.items() if not k.startswith('local_')})

    def test_global_area_frequency_with_many_tiny_faces(self):
        # One large and 100k small faces: expected mass is computed from areas,
        # not face counts. Repeated small face geometry is legal triangle soup input.
        eps = np.sqrt(1e-5)
        v = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.],
                      [3., 0., 0.], [3.+eps, 0., 0.], [3., eps, 0.]])
        f = np.vstack([np.array([[0, 1, 2]]), np.tile(np.array([[3, 4, 5]]), (100000, 1))])
        sample = sample_global_area_surface(v, f, seed=42, n_points=100000)
        expected = sample.double_area[0] / sample.double_area.sum()
        observed = (sample.filtered_face_indices == 0).mean()
        self.assertAlmostEqual(observed, expected, delta=.01)
        self.assertGreater(observed, .45)  # rejects uniform-face sampling (~1e-5)

    def test_deterministic_barycentric_inside(self):
        v, f = self.tetra()
        a = sample_global_area_surface(v, f, seed=42, n_points=4096)
        b = sample_global_area_surface(v, f, seed=42, n_points=4096)
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.filtered_face_indices, b.filtered_face_indices)
        self.assertTrue((a.barycentric >= 0).all())
        np.testing.assert_allclose(a.barycentric.sum(1), 1., atol=0, rtol=0)

    def test_invalid_degenerate_and_normalization_invariance(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [np.nan, 0., 0.]])
        f = np.array([[0, 1, 2], [0, 1, 3], [-1, 0, 1], [0, 1, 99], [0, 0, 0]])
        result = mesh_statistics_v2(v, f, seed=42)
        self.assertTrue(np.isfinite(list(result.values())).all())
        translated = mesh_statistics_v2(v[:3] * 7 + 11, np.array([[0, 1, 2]]), seed=42)
        original = mesh_statistics_v2(v[:3], np.array([[0, 1, 2]]), seed=42)
        self.assertEqual(original.keys(), translated.keys())
        np.testing.assert_allclose(list(original.values()), list(translated.values()), atol=1e-7)
        with self.assertRaises(ValueError):
            sample_global_area_surface(v[:1], np.array([[0, 0, 0]]), seed=42)


if __name__ == '__main__':
    unittest.main()
