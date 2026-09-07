import unittest
import numpy as np
from scripts.audit_label_consistency import postprocess


class LabelConsistencyTests(unittest.TestCase):
    def test_good_clears_defects_without_changing_input_or_quality(self):
        source = np.array([[1, 0, 1], [1, 1, 0]])
        expected = source.copy()
        actual = postprocess(source, 'good_clears_defects')
        np.testing.assert_array_equal(source, expected)
        np.testing.assert_array_equal(actual, [[0, 0, 1], [1, 1, 0]])

    def test_quality_from_defects_is_logically_consistent(self):
        actual = postprocess(np.array([[1, 0, 1], [0, 0, 0]]), 'quality_from_defects')
        np.testing.assert_array_equal(actual, [[1, 0, 0], [0, 0, 1]])
