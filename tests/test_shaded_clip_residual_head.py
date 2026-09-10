import copy
import unittest

import torch

from src.pointnext_local_residual_head import PointNeXtLocalResidualHead
from src.shaded_clip_residual_head import ShadedClipResidualHead


class ShadedResidualTests(unittest.TestCase):
    def test_initialization_rng_logits_and_base_gradients_match(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        historical = PointNeXtLocalResidualHead().train()
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(42)
        candidate = ShadedClipResidualHead().train()
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        for name, value in historical.state_dict().items():
            self.assertTrue(torch.equal(value, candidate.baseline.state_dict()[name]), name)
        views = torch.randn(3, 6, 3840)
        geometry = torch.randn(3, 766)
        shaded = torch.randn(3, 6, 2048)
        torch.manual_seed(99)
        reference = historical(views, geometry, None, None, None, None, False)
        reference.square().mean().backward()
        for enabled in (False, True):
            candidate.zero_grad(set_to_none=True)
            torch.manual_seed(99)
            result = candidate(views, geometry, shaded, enabled)
            result.square().mean().backward()
            self.assertTrue(torch.equal(reference, result))
            for name, param in historical.named_parameters():
                other = dict(candidate.baseline.named_parameters())[name]
                if param.grad is None:
                    self.assertIsNone(other.grad, name)
                else:
                    self.assertTrue(torch.equal(param.grad, other.grad), name)
            if enabled:
                self.assertGreater(float(candidate.shaded_output.weight.grad.abs().sum()), 0)

    def test_sham_optimizer_update_is_exact_and_branch_can_learn(self):
        torch.manual_seed(7)
        sham = ShadedClipResidualHead().train()
        actual = copy.deepcopy(sham)
        historical = copy.deepcopy(sham.baseline)
        views = torch.randn(4, 6, 3840)
        geometry = torch.randn(4, 766)
        shaded = torch.randn(4, 6, 2048)
        target = torch.zeros(4, 11)
        for model, enabled in [(historical, None), (sham, False), (actual, True)]:
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
            torch.manual_seed(99)
            logits = (model(views, geometry, None, None, None, None, False)
                      if enabled is None else model(views, geometry, shaded, enabled))
            torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        for name, value in historical.state_dict().items():
            self.assertTrue(torch.equal(value, sham.baseline.state_dict()[name]), name)
        actual.eval()
        with torch.no_grad():
            self.assertFalse(torch.equal(actual(views, geometry, shaded, True),
                                         actual(views, geometry, shaded, False)))


if __name__ == '__main__':
    unittest.main()
