import unittest

import torch
from torch.nn import functional as F

from scripts.vlm_sft_feasibility import LoRALinear, sparse_response_ce


class VlmSftTest(unittest.TestCase):
    def test_sparse_response_loss_and_gradients_match_full_ce(self):
        torch.manual_seed(3)
        hidden = torch.randn(2, 9, 7, requires_grad=True)
        other = hidden.detach().clone().requires_grad_(True)
        weight = torch.randn(19, 7)
        labels = torch.randint(0, 19, (2, 9))
        labels[:, :4] = -100
        labels[1, -2:] = -100
        sparse = sparse_response_ce(hidden, labels, weight)
        full = F.cross_entropy(F.linear(other, weight)[:, :-1].reshape(-1, 19),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
        self.assertTrue(torch.allclose(sparse, full, atol=1e-6))
        sparse.backward()
        full.backward()
        self.assertTrue(torch.allclose(hidden.grad, other.grad, atol=1e-6))

    def test_lora_updates_only_adapters_and_off_restores_base(self):
        torch.manual_seed(3)
        layer = LoRALinear(torch.nn.Linear(7, 5), rank=2, alpha=4)
        x = torch.randn(3, 7)
        initial = layer.base(x).detach()
        frozen = layer.base.weight.detach().clone()
        self.assertTrue(torch.equal(layer(x), initial))
        optimizer = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=.01)
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertGreater(float(layer.lora_b.grad.abs().sum()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(layer(x), initial))
        self.assertTrue(torch.equal(layer.base.weight, frozen))
        layer.enabled = False
        self.assertTrue(torch.equal(layer(x), initial))


if __name__ == "__main__":
    unittest.main()
