import unittest
import torch
from scripts.extract_dinov2_views import encode_view_chunks


class Dummy(torch.nn.Module):
    num_prefix_tokens=1
    def forward_features(self,x):return x


class TestViewChunking(unittest.TestCase):
    def test_order_and_descriptor_equivalence(self):
        x=torch.arange(12*5*3,dtype=torch.float32).reshape(12,5,3)
        for mode in ['mean','std']:
            full=encode_view_chunks(Dummy(),x,patch_pooling=mode)
            for size in [1,4,7]:
                torch.testing.assert_close(full,encode_view_chunks(Dummy(),x,patch_pooling=mode,chunk_size=size))
