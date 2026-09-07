import unittest
import torch
from src.frozen_view_head import FrozenOrderedHead

class OrderedHeadTest(unittest.TestCase):
    def test_order_matters_and_both_inputs_have_gradients(self):
        torch.manual_seed(42)
        m=FrozenOrderedHead(16,5,width=8).eval()
        x=torch.randn(3,6,16,requires_grad=True);g=torch.randn(3,5,requires_grad=True)
        p=m(x,g);self.assertEqual(p.shape,(3,11))
        self.assertFalse(torch.allclose(p,m(x.flip(1),g)))
        p.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(),0)
        self.assertGreater(g.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError):m(x[:,:5],g)
