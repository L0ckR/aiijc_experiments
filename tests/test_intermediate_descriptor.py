import unittest
import torch
from scripts.extract_dinov2_views import intermediate_descriptor

class IntermediateTest(unittest.TestCase):
    def test_cls_and_patch_halves_order(self):
        class Encoder:
            def forward_intermediates(self,x,indices,return_prefix_tokens,norm,output_fmt,intermediates_only):
                return [(torch.full((2,3,4),float(i)),torch.full((2,5,4),float(i+10))) for i in range(indices)]
        result=intermediate_descriptor(Encoder(),torch.zeros(2,3,8,8),4)
        self.assertEqual(result.shape,(2,32))
        expected=torch.tensor([10.]*4+[11.]*4+[12.]*4+[13.]*4+[0.]*4+[1.]*4+[2.]*4+[3.]*4)
        torch.testing.assert_close(result[0],expected)
