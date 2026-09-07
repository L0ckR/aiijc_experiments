"""Small isolation checks for the supervised compression experiment."""
import unittest
import numpy as np
from single19_cpu_pls import fit_projection


class ProjectionIsolationTest(unittest.TestCase):
    def test_held_out_rows_and_labels_do_not_change_fit(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(30, 8))
        y = rng.integers(0, 2, size=(30, 3))
        changed_x, changed_y = x.copy(), y.copy()
        changed_x[20:] = 1e6
        changed_y[20:] = 1 - changed_y[20:]
        for name in ('pls', 'pca'):
            a = fit_projection(name, x, y, 20, 4)
            b = fit_projection(name, changed_x, changed_y, 20, 4)
            np.testing.assert_array_equal(a.transform(x[:20]), b.transform(x[:20]))

    def test_invalid_split_and_component_count_rejected(self):
        x, y = np.ones((10, 8)), np.ones((10, 3))
        for count, components in ((0, 4), (11, 4), (5, 5)):
            with self.assertRaises(ValueError):
                fit_projection('pls', x, y, count, components)


if __name__ == '__main__':
    unittest.main()
