import unittest

import numpy as np

from src.calibration_thresholds import optimize_f1_thresholds


def f1(y, prediction):
    tp = int(np.sum((y == 1) & prediction))
    fp = int(np.sum((y == 0) & prediction))
    fn = int(np.sum((y == 1) & ~prediction))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


class ThresholdTests(unittest.TestCase):
    def test_upper_and_lower_clip_counterexamples(self):
        y = np.array([[0, 0], [1, 1]])
        p = np.array([[0.9994, 0.0004], [0.9996, 0.0006]])
        t = optimize_f1_thresholds(y, p)
        np.testing.assert_allclose(t, [0.9995, 0.0005], rtol=0, atol=1e-15)
        self.assertTrue(np.array_equal(p >= t, y))

    def test_all_negative_with_probability_one_predicts_none(self):
        y = np.zeros((3, 1), dtype=np.int8)
        p = np.array([[0.0], [0.8], [1.0]])
        t = optimize_f1_thresholds(y, p)
        self.assertGreater(t[0], 1.0)
        self.assertFalse((p >= t).any())

    def test_exact_bounds_ties_and_adjacent_float64(self):
        hi = np.float64(0.5)
        lo = np.nextafter(hi, -np.inf)
        y = np.array([[1, 0], [1, 1], [0, 0], [0, 0]])
        p = np.array([[hi, 1.0], [hi, 1.0], [lo, 0.0], [0.0, 0.0]])
        t = optimize_f1_thresholds(y, p)
        self.assertEqual(t.dtype, np.float64)
        self.assertEqual(t[0], hi)
        self.assertTrue(np.array_equal(p[:, 0] >= t[0], y[:, 0].astype(bool)))
        self.assertEqual(t[1], 0.5)
        self.assertTrue(np.array_equal(p[:, 1] >= t[1], np.array([1, 1, 0, 0], dtype=bool)))

    def test_matches_bruteforce_observed_group_cutoffs(self):
        rng = np.random.default_rng(20260908)
        for rows in (2, 3, 7, 19):
            for _ in range(50):
                y = rng.integers(0, 2, size=(rows, 4), dtype=np.int8)
                # Rounding deliberately creates ties and includes exact bounds.
                p = np.round(rng.random((rows, 4)), 2)
                p[0, 0] = 0.0
                p[-1, -1] = 1.0
                thresholds = optimize_f1_thresholds(y, p)
                for column in range(4):
                    actual = f1(y[:, column], p[:, column] >= thresholds[column])
                    candidates = np.unique(p[:, column])
                    candidates = np.r_[np.nextafter(candidates.max(), np.inf), candidates]
                    expected = max(f1(y[:, column], p[:, column] >= candidate) for candidate in candidates)
                    self.assertAlmostEqual(actual, expected, places=15)

    def test_contract_validation(self):
        with self.assertRaises(ValueError):
            optimize_f1_thresholds(np.zeros((2, 1)), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            optimize_f1_thresholds(np.array([[2]]), np.array([[0.5]]))
        with self.assertRaises(ValueError):
            optimize_f1_thresholds(np.array([[1]]), np.array([[np.nan]]))
        with self.assertRaises(ValueError):
            optimize_f1_thresholds(np.array([[1]]), np.array([[1.1]]))


if __name__ == "__main__":
    unittest.main()
