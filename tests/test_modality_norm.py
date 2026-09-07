import unittest
import torch
from src.frozen_view_head import ModalityLayerNorm, FrozenViewHead


class ModalityNormTest(unittest.TestCase):
    def test_separation_and_gradients(self):
        norm = ModalityLayerNorm(6, 4)
        x = torch.randn(3, 10)
        changed = x.clone()
        changed[:, 6:] *= 100
        torch.testing.assert_close(norm(x)[:, :6], norm(changed)[:, :6])
        model = FrozenViewHead(12, 8, width=16)
        model.global_head[0] = ModalityLayerNorm(48, 128)
        output = model(torch.randn(3, 6, 12), torch.randn(3, 8))
        self.assertEqual(output.shape, (3, 11))
        output.square().mean().backward()
        for param in model.global_head[0].parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
