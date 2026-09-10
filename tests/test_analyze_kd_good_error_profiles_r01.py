import unittest
import numpy as np
from scripts.analyze_kd_good_error_profiles_r01 import validate_fold_alignment

class FoldAlignmentTest(unittest.TestCase):
    def test_accepts_exact_outer_vector(self):
        validate_fold_alignment(np.array([0, 1, 1, 2]), np.array([1, 2]), 1, 2)

    def test_rejects_one_misaligned_held_row(self):
        with self.assertRaises(ValueError):
            validate_fold_alignment(np.array([0, 1, 2, 2]), np.array([1, 2]), 1, 2)

if __name__ == '__main__':
    unittest.main()
