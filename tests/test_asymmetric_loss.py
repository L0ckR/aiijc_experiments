import unittest
import torch
from src.frozen_view_head import asymmetric_loss

class ASLTest(unittest.TestCase):
    def test_zero_focusing_and_clip_equals_bce(self):
        x=torch.tensor([[-1.,2.],[.3,-.4]],requires_grad=True)
        y=torch.tensor([[0.,1.],[1.,0.]])
        loss=asymmetric_loss(x,y,0,0,0)
        torch.testing.assert_close(loss,torch.nn.functional.binary_cross_entropy_with_logits(x,y))
        loss.backward();self.assertTrue(torch.isfinite(x.grad).all())

    def test_extreme_logits_finite_and_no_grad_context_preserved(self):
        x=torch.tensor([[-100.,100.],[0.,0.]],requires_grad=True)
        y=torch.tensor([[1.,0.],[0.,1.]])
        loss=asymmetric_loss(x,y);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(x.grad).all())
        with torch.no_grad():
            asymmetric_loss(x,y)
            self.assertFalse(torch.is_grad_enabled())
