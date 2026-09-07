import unittest
import torch
from scripts.extract_dinov2_views import view_descriptor


class WithClassToken:
    num_prefix_tokens=1


class WithoutClassToken:
    num_prefix_tokens=0
    def forward_head(self,tokens,pre_logits=False):
        assert pre_logits
        return tokens.amax(1)


class ViewDescriptorTest(unittest.TestCase):
    def test_spatial_map_mean_max(self):
        x=torch.arange(8,dtype=torch.float32).reshape(1,2,2,2)
        torch.testing.assert_close(view_descriptor(object(),x),torch.tensor([[1.5,5.5,3.,7.]]))
        with self.assertRaises(ValueError):view_descriptor(object(),x,'std')
    def test_patch_dispersion_excludes_prefix_and_preserves_width(self):
        x=torch.tensor([[[100.,100.],[1.,3.],[3.,5.]]])
        torch.testing.assert_close(view_descriptor(WithClassToken(),x,'std'),torch.tensor([[100.,100.,1.,1.]]))
        with self.assertRaises(ValueError):view_descriptor(WithClassToken(),x,'unknown')

    def test_class_token_excluded_from_patch_average(self):
        x=torch.tensor([[[100.,100.],[1.,3.],[3.,5.]]])
        torch.testing.assert_close(view_descriptor(WithClassToken(),x),torch.tensor([[100.,100.,2.,4.]]))

    def test_no_class_token_uses_pretrained_pool_and_all_patches(self):
        x=torch.tensor([[[1.,3.],[3.,5.]]])
        torch.testing.assert_close(view_descriptor(WithoutClassToken(),x),torch.tensor([[3.,5.,2.,4.]]))
