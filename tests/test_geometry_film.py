import unittest
import torch
from src.frozen_view_head import FrozenViewHead


class TestGeometryFiLM(unittest.TestCase):
    def test_identity_and_gradient(self):
        torch.manual_seed(42)
        base=FrozenViewHead(12,7,width=8).eval()
        torch.manual_seed(42)
        film=FrozenViewHead(12,7,width=8,geometry_film=True).eval()
        x=torch.randn(3,6,12);g=torch.randn(3,7)
        torch.testing.assert_close(base(x,g),film(x,g))
        film(x,g).square().mean().backward()
        self.assertGreater(film.film.weight.grad.abs().sum().item(),0)
        self.assertTrue(torch.isfinite(film.film.weight.grad).all())

    def test_control_removes_condition_only(self):
        model=FrozenViewHead(12,7,width=8,geometry_film=True,film_control=True).eval()
        model(torch.randn(3,6,12),torch.randn(3,7)).square().mean().backward()
        self.assertEqual(model.film.weight.grad.abs().sum().item(),0)
        self.assertGreater(model.film.bias.grad.abs().sum().item(),0)
        self.assertGreater(model.geometry[1].weight.grad.abs().sum().item(),0)
