import unittest
import numpy as np
from scripts.analyze_stack7_neighborhoods import crossfold_neighbors, normalize, group_stats


class NeighborhoodTests(unittest.TestCase):
    def test_neighbor_lookup_excludes_same_fold_and_preserves_similarity(self):
        x = normalize(np.array([[1, 0], [.99, .01], [.98, .02], [0, 1], [.05, .95], [.1, .9]], dtype=np.float32))
        folds = np.array([0, 0, 1, 1, 2, 2])
        ids, similarity = crossfold_neighbors(x, folds, 2, 2)
        self.assertFalse(np.any(folds[ids] == folds[:, None]))
        self.assertEqual(ids[0, 0], 2)
        np.testing.assert_allclose(similarity, np.sum(x[:, None] * x[ids], axis=2), atol=1e-7)

    def test_confusion_denominators_keep_bad_and_good_separate(self):
        y = np.zeros((4, 11), dtype=np.int8); y[:2, -1] = 1
        p = y.copy(); p[0, -1] = 0; p[3, -1] = 1
        stats = group_stats(np.ones(4, bool), y, p)
        self.assertEqual(stats["quality_fp"], 1); self.assertEqual(stats["quality_fn"], 1)
        self.assertEqual(stats["false_good_rate_among_bad"], .5)
        self.assertEqual(stats["missed_good_rate_among_good"], .5)


if __name__ == "__main__":
    unittest.main()
