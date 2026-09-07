"""Validate exact grouped-F1 optimization against brute-force assignments."""
import itertools
import unittest
import numpy as np
from single19_cpu_duplicate_audit import grouped_f1_ceiling
from src.metrics import competition_score


class GroupedF1Tests(unittest.TestCase):
    def test_matches_brute_force_per_label_optimum(self):
        rng = np.random.default_rng(8)
        groups = np.array([0, 0, 1, 2, 2, 2, 3])
        y = rng.integers(0, 2, size=(len(groups), 11))
        result = grouped_f1_ceiling(y, groups)
        for j, actual in enumerate(result['per_label_f1'].values()):
            best = 0
            for assignment in itertools.product((0, 1), repeat=4):
                pred = np.array(assignment)[groups]
                denominator = int(y[:, j].sum() + pred.sum())
                expected = 2 * int((pred * y[:, j]).sum()) / denominator if denominator else 0
                best = max(best, expected)
            self.assertAlmostEqual(actual, best)

    def test_identical_conflicting_image_disambiguated_by_geometry(self):
        y = np.array([[0] * 10 + [1], [1] * 10 + [0]])
        image_only = grouped_f1_ceiling(y, ['same', 'same'])
        complete = grouped_f1_ceiling(y, ['same|geometry0', 'same|geometry1'])
        self.assertLess(image_only['score'], 20)
        self.assertAlmostEqual(complete['score'], 20)


if __name__ == '__main__':
    unittest.main()
