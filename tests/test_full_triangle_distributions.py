import unittest
import numpy as np
from src.canonical_stat_features import canonical_order
from src.stat_features import mesh_statistics
from src.full_triangle_distributions import full_triangle_distributions


class FullTriangleTests(unittest.TestCase):
    def test_uncapped_formula_parity_and_row_invariance(self):
        v = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 2.]])
        f = np.asarray([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
        full = full_triangle_distributions(v, f)
        baseline = mesh_statistics(*canonical_order(v, f))
        self.assertEqual(len(full), 127)
        np.testing.assert_array_equal(list(full.values()), [baseline[k] for k in full])
        perm = np.asarray([3, 1, 0, 2]); inverse = np.argsort(perm)
        self.assertEqual(full, full_triangle_distributions(v[perm], inverse[f[::-1]]))

    def test_all_faces_count_even_when_legacy_would_cap(self):
        v = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
        f = np.vstack([np.tile([0, 1, 2], (50001, 1)), np.tile([3, 5, 4], (999, 1))])
        full = full_triangle_distributions(v, f)
        # Positive/negative normal counts are exactly 50001 and 999; every face contributes.
        self.assertAlmostEqual(full['tri_normal2_mean'], (50001-999)/51000, places=14)


if __name__ == '__main__':
    unittest.main()
