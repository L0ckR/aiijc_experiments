import copy
import unittest

import numpy as np
import torch

from scripts.train_dino_duration_large_r02 import schedule_learning_rates, same_preprocessing, first_update_comparison
from src.training_contracts import accumulation_weight, microbatch_sizes


class DurationContractTests(unittest.TestCase):
    def test_scaler_json_lists_match_checkpoint_arrays_without_tolerance(self):
        left = {'columns': ['a'], 'mean': [1.0], 'std': [2.0], 'median': [0.0]}
        right = {'columns': ['a'], 'mean': np.array([1.0]), 'std': np.array([2.0]), 'median': np.array([0.0])}
        self.assertTrue(same_preprocessing(left, right))
        right['mean'][0] = 1.001
        self.assertFalse(same_preprocessing(left, right))

    def test_six_epoch_schedule_matches_actual_optimizer(self):
        a, b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.AdamW([{'params': [a], 'lr': 1e-5}, {'params': [b], 'lr': 5e-5}])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6)
        observed = []
        for _ in range(6):
            observed.append([group['lr'] for group in optimizer.param_groups])
            optimizer.step()
            scheduler.step()
        np.testing.assert_allclose(observed, schedule_learning_rates(6), rtol=1e-14, atol=0)
        self.assertEqual(observed[0], schedule_learning_rates(3)[0])
        self.assertGreater(observed[1][0], schedule_learning_rates(3)[1][0])

    def test_tail_update_uses_five_objects_and_counts_4098_updates(self):
        sizes = microbatch_sizes(5461, 2)
        self.assertEqual(sizes[-3:], [2, 2, 1])
        self.assertEqual((len(sizes) + 3) // 4 * 6, 4098)
        self.assertEqual([accumulation_weight(i, sizes, 4) for i in range(2728, 2731)], [.4, .4, .2])


class FirstUpdateGuardTests(unittest.TestCase):
    def setUp(self):
        self.reference = {'block_gradient_norms': {'8': .8179442882537842, '9': .9185327291488647, '10': 1.1340867280960083, '11': 1.034148097038269}, 'sampled_parameter': 'backbone.blocks.8.norm1.weight', 'parameter_max_update': 1.049041748046875e-05}
        self.guard = {'norm_rtol': 1e-5, 'norm_atol': 1e-6}

    def test_accepts_measured_backward_roundoff(self):
        observed = copy.deepcopy(self.reference)
        observed['block_gradient_norms'].update({'8': .8179471492767334, '9': .918530285358429})
        result = first_update_comparison(observed, self.reference, self.guard)
        self.assertTrue(result['pass'])
        self.assertEqual(result['norms']['8']['absolute_difference'], 2.86102294921875e-6)

    def test_rejects_material_nonfinite_and_nonpositive_norms(self):
        for value in (1.0, float('nan'), float('inf'), 0.0, -.8):
            observed = copy.deepcopy(self.reference)
            observed['block_gradient_norms']['8'] = value
            self.assertFalse(first_update_comparison(observed, self.reference, self.guard)['pass'])

    def test_exact_parameter_identity_and_update_stay_required(self):
        for key, value in [('sampled_parameter', 'backbone.blocks.9.norm1.weight'), ('parameter_max_update', self.reference['parameter_max_update'] + 1e-12)]:
            observed = copy.deepcopy(self.reference)
            observed[key] = value
            self.assertFalse(first_update_comparison(observed, self.reference, self.guard)['pass'])

    def test_rejects_changed_tolerance_and_missing_blocks(self):
        with self.assertRaises(AssertionError):
            first_update_comparison(self.reference, self.reference, {'norm_rtol': 1e-4, 'norm_atol': 1e-6})
        observed = copy.deepcopy(self.reference)
        del observed['block_gradient_norms']['8']
        with self.assertRaises(AssertionError):
            first_update_comparison(observed, self.reference, self.guard)


if __name__ == '__main__':
    unittest.main()
