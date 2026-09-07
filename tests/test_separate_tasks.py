import unittest
import torch
from src.frozen_view_head import FrozenSeparateTasks

class SeparateTaskTest(unittest.TestCase):
    def test_quality_backward_does_not_train_defect_branch(self):
        model=FrozenSeparateTasks(16,5)
        output=model(torch.randn(2,6,16),torch.randn(2,5))
        self.assertEqual(output.shape,(2,11));output[:,-1].sum().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.quality.parameters() if p.grad is not None),0)
        self.assertEqual(sum(p.grad.abs().sum().item() for p in model.defects.parameters() if p.grad is not None),0)
