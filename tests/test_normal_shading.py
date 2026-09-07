import unittest
import numpy as np
from PIL import Image
from src.normal_shading import NormalShading


class NormalShadingTest(unittest.TestCase):
    def test_background_geometry_and_determinism(self):
        raw=np.array([[[255,255,255],[128,128,255]],[[128,128,0],[255,128,128]]],dtype=np.uint8)
        transform=NormalShading();out=np.asarray(transform(Image.fromarray(raw)))
        self.assertEqual(out.shape,raw.shape)
        np.testing.assert_array_equal(out[0,0],255)
        self.assertTrue((out[raw.min(-1)<245]<245).all())
        np.testing.assert_array_equal(out[...,0],out[...,1])
        np.testing.assert_array_equal(out,np.asarray(transform(Image.fromarray(raw))))
