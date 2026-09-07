import unittest
import torch
from src.frozen_view_head import FrozenQueryHead


class QueryHeadTest(unittest.TestCase):
    def test_shape_gradients_and_view_permutation(self):
        torch.manual_seed(42)
        model=FrozenQueryHead(16,5,width=16).eval()
        x=torch.randn(3,6,16,requires_grad=True);g=torch.randn(3,5,requires_grad=True)
        output=model(x,g)
        self.assertEqual(output.shape,(3,11))
        torch.testing.assert_close(output,model(x.flip(1),g),atol=1e-6,rtol=1e-5)
        output.sum().backward()
        for grad in (x.grad,g.grad,model.queries.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(),0)
