import unittest

import numpy as np
import torch

from src.conditional_expert_router_r01 import (
    ConditionalExpertRouter,
    FeatureStandardizer,
    expected_loss,
    hard_probability,
    soft_probability,
)


class ConditionalExpertRouterTests(unittest.TestCase):
    def setUp(self):
        self.experts = torch.tensor([[0.1, 0.4, 0.9, 0.2, 0.3, 0.7, 0.6], [0.8, 0.2, 0.5, 0.1, 0.4, 0.6, 0.3]], dtype=torch.float32)

    def test_hard_route_is_an_existing_probability_and_tie_is_first_index(self):
        weights = torch.tensor([[0.5, 0.5, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0]], dtype=torch.float32)
        values, indices = hard_probability(weights, self.experts, return_indices=True)
        self.assertTrue(torch.equal(indices, torch.tensor([0, 5])))
        self.assertTrue(torch.equal(values, torch.tensor([0.1, 0.6])))

    def test_soft_mixture_stays_inside_expert_bounds(self):
        weights = torch.tensor([[.1, .2, .3, .1, .1, .1, .1], [.2, .1, .1, .2, .1, .2, .1]], dtype=torch.float32)
        value = soft_probability(weights, self.experts)
        self.assertTrue(torch.all(value >= self.experts.min(1).values))
        self.assertTrue(torch.all(value <= self.experts.max(1).values))

    def test_prediction_is_label_free_and_zero_context_is_global_uniform_control(self):
        router = ConditionalExpertRouter(5)
        self.assertTrue(torch.equal(router.linear.weight, torch.zeros_like(router.linear.weight)))
        self.assertTrue(torch.equal(router.linear.bias, torch.zeros_like(router.linear.bias)))
        context = torch.ones(2, 5)
        weights = router.gate_weights(context)
        self.assertTrue(torch.equal(weights, torch.full((2, 7), 1 / 7)))
        self.assertEqual(tuple(soft_probability(weights, self.experts).shape), (2,))
        self.assertEqual(tuple(hard_probability(weights, self.experts).shape), (2,))

    def test_standardizer_is_one_shot_dev_only_state(self):
        dev = np.array([[0., 10.], [2., 14.], [4., 18.]], dtype=np.float32)
        calibration = np.array([[100., -100.]], dtype=np.float32)
        scaler = FeatureStandardizer(2).fit(dev)
        saved = scaler.state_dict()
        self.assertTrue(np.allclose(scaler.transform(dev)[1], 0, atol=1e-6))
        scaler.transform(calibration)
        self.assertTrue(np.array_equal(saved["median"], scaler.state_dict()["median"]))
        self.assertEqual(saved["fit_rows"], 3)
        with self.assertRaises(RuntimeError):
            scaler.fit(calibration)

    def test_expected_loss_matches_formula_and_blocks_expert_gradients(self):
        experts = self.experts.clone().requires_grad_()
        weights = torch.tensor([[.25, .75, 0, 0, 0, 0, 0], [.5, .5, 0, 0, 0, 0, 0]], dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([1, 0], dtype=torch.int64)
        actual = expected_loss(weights, experts, labels)
        manual = torch.stack((-.25 * torch.log(experts[0, 0]) - .75 * torch.log(experts[0, 1]), -.5 * torch.log1p(-experts[1, 0]) - .5 * torch.log1p(-experts[1, 1]))).mean()
        self.assertTrue(torch.allclose(actual, manual))
        actual.backward()
        self.assertIsNone(experts.grad)
        self.assertIsNotNone(weights.grad)

    def test_nonbinary_labels_are_rejected_before_cast(self):
        weights = torch.full((2, 7), 1 / 7, dtype=torch.float32)
        with self.assertRaises(ValueError):
            expected_loss(weights, self.experts, np.array([0.0, 0.5], dtype=np.float32))
        with self.assertRaises(ValueError):
            expected_loss(weights, self.experts, np.array([0.0, 1.0 + 1e-9], dtype=np.float64))

    def test_identical_experts_have_no_relative_gate_gradient(self):
        router = ConditionalExpertRouter(3)
        context = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        experts = torch.full((2, 7), 0.3)
        expected_loss(router(context), experts, torch.tensor([0, 1])).backward()
        # A common floating-point gradient residue cannot change relative gate logits.
        self.assertTrue(torch.equal(router.linear.weight.grad, router.linear.weight.grad[:1].expand_as(router.linear.weight.grad)))
        self.assertTrue(torch.equal(router.linear.bias.grad, router.linear.bias.grad[:1].expand_as(router.linear.bias.grad)))


if __name__ == "__main__":
    unittest.main()
