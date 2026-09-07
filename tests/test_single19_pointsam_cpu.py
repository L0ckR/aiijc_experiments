import unittest
from pathlib import Path
import numpy as np
from src.single19_pointsam_cpu import raw_points, reference_fps, source_grouping

SOURCE = Path(__file__).resolve().parents[1]/'reports/single19_pointsam_candidate/metadata/pc_sam__model__common.py'


class PointSAMCPUTests(unittest.TestCase):
    def test_raw_open_determinism_normalization_and_no_repair(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        before = v.tobytes(), f.tobytes()
        a, rgb, s = raw_points(v, f, 'open', 10000)
        np.random.seed(993)
        np.random.random(79)
        b, again, _ = raw_points(v, f, 'open', 10000)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(rgb, again)
        np.testing.assert_allclose(rgb, .4)
        self.assertEqual(before, (v.tobytes(), f.tobytes()))
        self.assertLess(np.abs(a.mean(0)).max(), 1e-6)
        self.assertAlmostEqual(np.linalg.norm(a, axis=1).max(), 1, places=6)
        self.assertEqual(s['faces'], 1)
        self.assertTrue(np.all(a[:, 2] == 0))

    def test_scale_side_information_and_item_separation(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        a, _, s = raw_points(v, f, 'same', 100)
        b, _, t = raw_points(v*1e-8, f, 'same', 100)
        np.testing.assert_allclose(a, b, atol=1e-7)
        np.testing.assert_allclose(np.array(s['raw_extent'])*1e-8, t['raw_extent'])
        c, _, _ = raw_points(v, f, 'different', 100)
        self.assertFalse(np.array_equal(a, c))

    def test_reject_degenerate_invalid_and_over_budget(self):
        v = np.zeros((3, 3))
        for f in [np.array([[0, 1, 2]]), np.array([[0, 1, 3]]), np.zeros((100001, 3), int)]:
            with self.assertRaises(ValueError):
                raw_points(v, f, 'bad')
        with self.assertRaises(ValueError):
            raw_points(v, np.array([[0., 1, 2]]), 'bad')

    def test_fps_ties_duplicates_and_known_centers(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(reference_fps(v, 4), [0, 1, 2, 0])
        with self.assertRaises(ValueError):
            reference_fps(v, 5)

    def test_pinned_group_features_and_geometric_neighbor_sets(self):
        v = np.array([[0., 0, 0], [.1, 0, 0], [.4, 0, 0], [1, 0, 0]], np.float32)
        rgb = np.arange(12, dtype=np.float32).reshape(4, 3)/12
        out = source_grouping(v, rgb, 2, 2, SOURCE)
        idx = out['knn_idx'].numpy()[0]
        centers = out['centers'].numpy()[0]
        self.assertEqual(set(idx[0]), {0, 1})
        self.assertEqual(set(idx[1]), {2, 3})
        expected = np.concatenate((v[idx]-centers[:, None], rgb[idx]), axis=-1)
        np.testing.assert_array_equal(out['features'].numpy()[0], expected)
        again = source_grouping(v, rgb, 2, 2, SOURCE)
        for key in out:
            np.testing.assert_array_equal(out[key].numpy(), again[key].numpy())


if __name__ == '__main__':
    unittest.main()
