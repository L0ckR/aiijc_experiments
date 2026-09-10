import unittest
import numpy as np

from scripts.analyze_dino_good_training_coverage import make_cohorts, neighbor_statistics, validate_ids


class CoverageContracts(unittest.TestCase):
    def test_reference_only_and_known_neighbor_labels(self):
        reference = np.eye(3, dtype=np.float32)
        query = np.array([[1., .2, .1]], dtype=np.float32)
        indices, similarities, statistics = neighbor_statistics(query, reference, [True, False, True], 2, 2, 1)
        np.testing.assert_array_equal(indices, [[0, 1]])
        np.testing.assert_allclose(similarities, [[1, .2]])
        np.testing.assert_allclose(statistics, [[.5, 1, .2, .8, .55]])

    def test_reject_overlap_duplicate_and_missing_complement(self):
        validate_ids(['q'], ['t'], ['c'], ['q', 't', 'c'])
        for args in [(['t'], ['t'], ['c'], ['t', 'c']),
                     (['q', 'q'], ['t'], ['c'], ['q', 't', 'c']),
                     (['q'], ['t'], ['c'], ['q', 't', 'c', 'missing'])]:
            with self.assertRaises(ValueError):
                validate_ids(*args)

    def test_cohorts_only_true_good_and_seed_intersection(self):
        predictions = {}
        for seed in [42, 43]:
            for name, last in [('last4', [1, 1, 0, 0, 1]), ('all12', [0, 1, 1, 0, 0])]:
                matrix = np.zeros((5, 11), dtype=np.int8)
                matrix[:, -1] = last
                predictions[f'{name}_{seed}_prediction'] = matrix
        cohorts = make_cohorts(np.array([1, 1, 1, 1, 0], bool), predictions, [42, 43])
        self.assertEqual(cohorts['lost_both_seeds'].tolist(), [True, False, False, False, False])
        self.assertEqual(sum(int(cohorts['seed42_' + key].sum()) for key in
                             ['lost', 'retained', 'recovered', 'persistent_miss']), 4)


if __name__ == '__main__':
    unittest.main()
