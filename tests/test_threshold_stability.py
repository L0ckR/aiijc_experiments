import unittest
import numpy as np
from scripts.audit_threshold_stability import grid_thresholds


class ThresholdStabilityTests(unittest.TestCase):
    def test_separated_classes_are_classified_correctly(self):
        y = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
        p = np.where(y, .9, .1)
        for radius in [0, 2, 5]:
            t = grid_thresholds(y, p, .01, radius)
            np.testing.assert_array_equal(p >= t, y)

    def test_absent_positive_class_has_threshold_one(self):
        t = grid_thresholds(np.zeros((3, 1)), np.full((3, 1), .5))
        np.testing.assert_array_equal(t, [1.])
