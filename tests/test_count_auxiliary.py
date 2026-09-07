import unittest
import torch
from src.frozen_view_head import FrozenViewHead


class CountAuxiliaryTest(unittest.TestCase):
    def test_shared_gradients_and_unchanged_inference(self):
        model=FrozenViewHead(12,8,width=16)
        model.count_head=torch.nn.Linear(48+128,11)
        model.eval()
        x=torch.randn(4,6,12);g=torch.randn(4,8)
        logits,count=model(x,g,return_count=True)
        torch.testing.assert_close(logits,model(x,g))
        self.assertEqual(count.shape,(4,11))
        torch.nn.functional.cross_entropy(count,torch.tensor([0,1,2,3])).backward()
        self.assertGreater(float(model.project[1].weight.grad.abs().sum()),0)
        self.assertGreater(float(model.geometry[1].weight.grad.abs().sum()),0)
