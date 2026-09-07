import unittest
import numpy as np
from scripts.screen_feature_ideas import mask_earlier_blocks

class LayerMaskTest(unittest.TestCase):
    def test_only_final_cls_and_patch_chunks_remain(self):
        x=np.ones((2,6,32),dtype=np.float32);y=mask_earlier_blocks(x,4)
        self.assertEqual(y.shape,x.shape)
        self.assertEqual(y.sum(),2*6*8)
        np.testing.assert_array_equal(y[...,12:16],1)
        np.testing.assert_array_equal(y[...,28:32],1)
        np.testing.assert_array_equal(x,1)
        with self.assertRaises(ValueError):mask_earlier_blocks(x,1)
