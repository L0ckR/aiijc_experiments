import unittest
import numpy as np
from src.single19_dora_raw_policy import sample_raw_policy, POLICIES


class RawPolicyTests(unittest.TestCase):
    def test_open_fallback_independent_deterministic_and_scale(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        for policy in POLICIES:
            before = v.tobytes(), f.tobytes()
            a, b, stats = sample_raw_policy(v, f, 'open', 128, policy)
            np.random.seed(14)
            np.random.random(77)
            x, y, _ = sample_raw_policy(v, f, 'open', 128, policy)
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)
            self.assertFalse(np.array_equal(a[:, :3], b[:, :3]))
            self.assertEqual(before, (v.tobytes(), f.tobytes()))
            self.assertEqual(stats['boundary_edges'], 3)
            self.assertTrue(stats['sharp_fallback_uniform'])
            scaled, _, _ = sample_raw_policy(v*1e-10, f, 'open', 128, policy)
            np.testing.assert_allclose(a, scaled, atol=1e-7)

    def test_crease_shared_positions_and_normal_difference(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        f = np.array([[0, 1, 2], [1, 0, 3]])
        a, b, stats = sample_raw_policy(v, f, 'crease', 256, 'face')
        x, y, _ = sample_raw_policy(v, f, 'crease', 256, 'area_weighted_vertex')
        self.assertEqual(stats['sharp_manifold_edges'], 1)
        np.testing.assert_array_equal(a[:, :3], x[:, :3])
        np.testing.assert_array_equal(b[:, :3], y[:, :3])
        self.assertTrue(np.any(np.abs(b[:, 3:]-y[:, 3:]) > .1))
        for cloud in (a, b, x, y):
            np.testing.assert_allclose(np.linalg.norm(cloud[:, 3:], axis=1), 1, atol=1e-6)

    def test_opposite_winding_vertex_cancellation_uses_face_fallback(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2], [2, 1, 0]])
        a, b, s = sample_raw_policy(v, f, 'cancel', 64, 'area_weighted_vertex')
        self.assertEqual(s['normal_fallbacks'], {'coarse': 64, 'sharp': 64})
        self.assertEqual(s['invalid_vertex_normals'], 3)
        self.assertTrue(set(a[:, 5]) == {-1., 1.})

    def test_nonmanifold_and_unwelded_seam_retained(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]])
        f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
        _, _, s = sample_raw_policy(v, f, 'nonmanifold', 64)
        self.assertEqual(s['nonmanifold_edges'], 1)
        self.assertTrue(s['sharp_fallback_uniform'])
        unwelded = v[f[:2]].reshape(-1, 3)
        _, _, s = sample_raw_policy(unwelded, np.arange(6).reshape(2, 3), 'seam', 64)
        self.assertEqual(s['coincident_extra_vertices'], 2)
        self.assertEqual(s['boundary_edges'], 6)
        self.assertTrue(s['sharp_fallback_uniform'])

    def test_reject_invalid_and_budget_without_mutating(self):
        v = np.zeros((3, 3))
        for f in [np.array([[0, 1, 2]]), np.array([[0, 1, 3]]), np.zeros((100001, 3), int)]:
            with self.assertRaises(ValueError):
                sample_raw_policy(v, f, 'invalid', 64)
        with self.assertRaises(ValueError):
            sample_raw_policy(v, np.array([[0., 1, 2]]), 'invalid', 64)


if __name__ == '__main__':
    unittest.main()
