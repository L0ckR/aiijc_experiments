import unittest

import numpy as np

from scripts.train_conditional_expert_router_r01 import _context, _predictions, _quality_stats


class RunnerContractTest(unittest.TestCase):
    def test_hard_preserves_original_float64_source_and_tie(self):
        p = np.full((2, 7), .100000000012345, dtype=np.float64)
        p[1, 4] = .900000000012345
        weights = np.full((2, 7), 1/7, dtype=np.float64)
        weights[1] = np.eye(7)[4]
        hard, soft, index = _predictions(weights, p)
        np.testing.assert_array_equal(index, [0, 4])
        np.testing.assert_array_equal(hard, p[np.arange(2), index])
        self.assertNotEqual(hard[0], float(np.float32(hard[0])))
        self.assertTrue(np.all(soft >= p.min(1)) and np.all(soft <= p.max(1)))

    def test_ablations_apply_after_shared_standardization(self):
        x = np.ones((3, 2468), dtype=np.float32)
        self.assertFalse(_context(x, 'global').any())
        score = _context(x, 'score_only')
        self.assertTrue((score[:, :77] == 1).all())
        self.assertFalse(score[:, 77:].any())
        self.assertTrue((x == 1).all())

    def test_quality_ap_uses_real_raw_values(self):
        truth = np.array([0, 1, 0, 1], dtype=np.int8)
        good = _quality_stats(truth, np.array([.1, .9, .2, .8]), truth)
        reversed_ranking = _quality_stats(truth, np.array([.9, .1, .8, .2]), truth)
        self.assertEqual(good['f1'], 1)
        self.assertEqual(good['ap'], 1)
        self.assertLess(reversed_ranking['ap'], good['ap'])


if __name__ == '__main__':
    unittest.main()
