import unittest
import numpy as np
from src.layered_depth_features_r01 import FEATURE_NAMES, SECOND_INDICES, summarize_view


class SummaryTests(unittest.TestCase):
    def test_background_does_not_change_quantiles(self):
        first = np.array([[.4, .4], [.8, 0.]])
        second = np.array([[.1, .2], [0., 0.]])
        mask1 = np.array([[True, True], [True, False]])
        mask2 = np.array([[True, True], [False, False]])
        actual = summarize_view(first, second, mask1, mask2)
        np.testing.assert_allclose(actual, [.75, .4, .4, .6, 2/3, .225, .25, .275])

    def test_absent_layers_are_explicit_zero(self):
        first = np.full((2, 2), .6)
        mask1 = np.ones((2, 2), bool)
        empty = np.zeros((2, 2), bool)
        np.testing.assert_allclose(summarize_view(first, first * 0, mask1, empty), [1, .6, .6, .6, 0, 0, 0, 0])
        np.testing.assert_array_equal(summarize_view(first * 0, first * 0, empty, empty), np.zeros(8))

    def test_slot_contract_is_interleaved_by_view(self):
        self.assertEqual(len(FEATURE_NAMES), 48)
        self.assertEqual(len(set(FEATURE_NAMES)), 48)
        self.assertEqual(SECOND_INDICES.tolist(), [v*8+j for v in range(6) for j in range(4, 8)])

    def test_invalid_second_is_rejected(self):
        a = np.ones((2, 2))
        m = np.ones((2, 2), bool)
        with self.assertRaises(ValueError):
            summarize_view(a, a, m, m)
        with self.assertRaises(ValueError):
            summarize_view(a, a * 0, ~m, m)


if __name__ == "__main__":
    unittest.main()
