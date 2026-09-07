import unittest
import numpy as np
from scripts.build_failure_gallery import select_errors


class FailureGalleryTests(unittest.TestCase):
    def test_selects_only_observed_errors_in_each_category(self):
        truth = np.array([[0, 0], [1, 1]])
        probabilities = np.array([[.9, .8], [.1, .2]])
        thresholds = np.full((2, 2), .5)
        selected = select_errors(truth, probabilities, thresholds)
        self.assertEqual(len(selected), 4)
        for category, i, j in selected:
            self.assertNotEqual(truth[i, j], probabilities[i, j] >= thresholds[i, j])
            self.assertEqual(j == 1, category.startswith('quality'))

    def test_no_errors_produces_no_cases(self):
        truth = np.array([[0, 1]])
        self.assertEqual(select_errors(truth, np.array([[.1, .9]]), np.full((1, 2), .5)), [])
