import unittest
import torch
from src.frozen_view_head import FrozenViewHead
from src.single19_visual_geo_gate import VisualGeometryGate


class VisualGeometryGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_base_initialization_rng_and_predictions_exact(self):
        torch.manual_seed(42)
        base = FrozenViewHead(12, 5, width=8)
        rng = torch.random.get_rng_state().clone()
        torch.manual_seed(42)
        candidate = VisualGeometryGate(12, 5, width=8)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        for key, value in base.state_dict().items():
            torch.testing.assert_close(value, candidate.state_dict()[key], rtol=0, atol=0)
        views, geometry = torch.randn(3, 6, 12), torch.randn(3, 5)
        torch.manual_seed(9)
        expected = base(views, geometry)
        torch.manual_seed(9)
        torch.testing.assert_close(expected, candidate(views, geometry), rtol=0, atol=0)

    def test_control_condition_invariance_and_same_parameters(self):
        torch.manual_seed(42)
        candidate = VisualGeometryGate(12, 5, width=8)
        torch.manual_seed(42)
        control = VisualGeometryGate(12, 5, width=8, zero_condition=True)
        for key, value in candidate.state_dict().items():
            torch.testing.assert_close(value, control.state_dict()[key], rtol=0, atol=0)
        with torch.no_grad():
            control.visual_geometry_gate.weight.fill_(.1)
        visual, geometry = torch.randn(3, 24), torch.randn(3, 128)
        torch.testing.assert_close(control.condition_geometry(visual, geometry),
                                   control.condition_geometry(visual * 10, geometry), rtol=0, atol=0)

    def test_gate_learns_visual_interaction_and_control_has_no_visual_gradient(self):
        for zero in (False, True):
            torch.manual_seed(42)
            model = VisualGeometryGate(12, 5, width=8, zero_condition=zero)
            logits = model(torch.randn(3, 6, 12), torch.randn(3, 5))
            logits.square().mean().backward()
            grad = model.visual_geometry_gate.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad.abs().sum().item() == 0, zero)
            self.assertGreater(model.visual_geometry_gate.bias.grad.abs().sum().item(), 0)
