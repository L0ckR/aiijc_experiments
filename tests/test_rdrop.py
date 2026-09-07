import unittest
import torch
from src.frozen_view_head import symmetric_bernoulli_kl


class RDropTest(unittest.TestCase):
    def test_symmetry_zero_identity_finite_extremes(self):
        a=torch.tensor([[-100.,0.,100.]],requires_grad=True)
        b=torch.tensor([[100.,1.,-100.]],requires_grad=True)
        loss=symmetric_bernoulli_kl(a,b)
        self.assertTrue((loss>=0).all())
        torch.testing.assert_close(loss,symmetric_bernoulli_kl(b,a))
        torch.testing.assert_close(symmetric_bernoulli_kl(a,a),torch.zeros_like(a))
        loss.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all());self.assertTrue(torch.isfinite(b.grad).all())
