import unittest
import torch
from src.frozen_view_head import generalized_binary_loss


class GeneralizedLossTest(unittest.TestCase):
    def test_bce_limit_finite_extremes_and_correctness(self):
        x=torch.tensor([[-100.,0.,100.]],requires_grad=True)
        y=torch.tensor([[1.,0.,0.]]);w=torch.ones(3)
        loss=generalized_binary_loss(x,y,w);loss.sum().backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        z=torch.tensor([[-1.,0.,1.]])
        torch.testing.assert_close(generalized_binary_loss(z,y,w,q=1e-5),
            torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none'),atol=2e-5,rtol=2e-5)
        self.assertLess(generalized_binary_loss((2*y-1)*5,y,w).sum(),generalized_binary_loss(z,y,w).sum())
