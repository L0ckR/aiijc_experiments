import unittest
import torch
from src.quality_ranking import quality_ranking_loss


class QualityRankingTests(unittest.TestCase):
    def test_gradient_orders_quality(self):
        logits = torch.tensor([0., 0.], requires_grad=True)
        loss = quality_ranking_loss(logits, torch.tensor([1., 0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad[0].item(), 0)
        self.assertGreater(logits.grad[1].item(), 0)
        self.assertLess(quality_ranking_loss(torch.tensor([2., -2.]), torch.tensor([1., 0.])), loss)

    def test_single_class_is_differentiable_zero(self):
        for target in (0., 1.):
            logits = torch.randn(4, requires_grad=True)
            loss = quality_ranking_loss(logits, torch.full((4,), target))
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertTrue(torch.equal(logits.grad, torch.zeros(4)))

    def test_extreme_logits_are_finite(self):
        logits = torch.tensor([-1000., 1000.], requires_grad=True)
        loss = quality_ranking_loss(logits, torch.tensor([1., 0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
