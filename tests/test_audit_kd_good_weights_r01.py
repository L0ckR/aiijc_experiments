import unittest
import numpy as np
from scripts.audit_kd_good_weights_r01 import expected_weights, helpers


class IndependentWeightAuditTests(unittest.TestCase):
    def test_weights_separate_quality_hard_disagreement_from_bad_rows(self):
        y = np.zeros((6, 11), np.int8); y[:4, -1] = 1
        t = np.full((6, 11), .8, np.float32); t[[0, 5], -1] = .2
        w = expected_weights(y, t)
        np.testing.assert_allclose(w, [2, 2/3, 2/3, 2/3, 1, 1])

    def test_invalid_compensation_cannot_be_clipped_into_a_new_recipe(self):
        y = np.zeros((4, 11), np.int8); y[:, -1] = 1
        t = np.full((4, 11), .8); t[:2, -1] = .2
        with self.assertRaises(ValueError): expected_weights(y, t)

    def test_metric_weights_defects_by_support_and_quality_separately(self):
        y = np.zeros((3, 11), np.int8); y[:2, 0] = 1; y[2, 1] = 1; y[2, -1] = 1
        b = y.copy(); b[:, 1] = 0; b[:, -1] = 0
        score = helpers.manual(y, b)[0]
        self.assertAlmostEqual(score['quality_f1'], 0)
        self.assertAlmostEqual(score['artefacts_f1'], 2/3)
        self.assertAlmostEqual(score['score'], 20/3)


if __name__ == '__main__': unittest.main()
