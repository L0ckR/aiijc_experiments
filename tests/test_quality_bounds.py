import unittest
import torch
from src.frozen_view_head import quality_bound_penalty


class TestQualityBounds(unittest.TestCase):
    def test_feasible_marginals(self):
        probabilities=torch.tensor([[.4,.4,.4],[.1,.1,.85]])
        self.assertEqual(quality_bound_penalty(probabilities.logit()).item(),0)

    def test_both_violations(self):
        probabilities=torch.tensor([[.8,.2,.7],[.1,.1,.1]])
        logits=probabilities.logit().requires_grad_()
        loss=quality_bound_penalty(logits)
        torch.testing.assert_close(loss,torch.tensor((.5**2+.7**2)/2))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[0,-1].item(),0)
        self.assertLess(logits.grad[1,-1].item(),0)
