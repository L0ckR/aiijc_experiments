import unittest
import torch
from unittest.mock import patch
from scripts.replay_nested_seven_gpu_producer_r02 import move_for_inference

class DeviceDispatch(unittest.TestCase):
    def test_actual_module_cpu_channels_last(self):
        model=torch.nn.Conv2d(3,4,3)
        moved=move_for_inference(model,'convnext',device='cpu')
        self.assertIs(moved,model)
        self.assertTrue(model.weight.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(model(torch.zeros(1,3,8,8)).shape,(1,4,6,6))

    def test_cuda_dispatch_uses_to_not_cuda_method(self):
        model=torch.nn.Linear(2,3)
        with patch.object(model,'to',return_value=model) as to,patch.object(model,'cuda',side_effect=AssertionError('wrong API')):
            move_for_inference(model,'convnext')
            to.assert_called_once_with(device='cuda',memory_format=torch.channels_last)
        with patch.object(model,'to',return_value=model) as to:
            move_for_inference(model,'partial_vit')
            to.assert_called_once_with(device='cuda')

if __name__=='__main__':unittest.main()
