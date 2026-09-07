import unittest
import numpy as np
from PIL import Image
from src.foreground_crop import ForegroundCrop,detail_quadrants


class CropTest(unittest.TestCase):
    def test_empty_view_unchanged(self):
        image=Image.new('RGB',(40,30),'white')
        np.testing.assert_array_equal(ForegroundCrop()(image),image)

    def test_foreground_preserved_with_white_square_margin(self):
        x=np.full((50,60,3),255,dtype=np.uint8);x[10:20,20:40]=[80,120,200]
        result=np.asarray(ForegroundCrop()(Image.fromarray(x)))
        self.assertEqual(result.shape,(24,24,3))
        self.assertEqual(np.count_nonzero(result.min(2)<245),200)
        self.assertTrue((result[0]==255).all())
        self.assertEqual(x.shape,(50,60,3))

    def test_detail_quadrants_are_fixed_overlapping_square_crops(self):
        image=Image.fromarray(np.zeros((80,100,3),dtype=np.uint8))
        crops=detail_quadrants(image,ratio=.75)
        self.assertEqual(len(crops),4)
        self.assertEqual({x.size for x in crops},{(60,60)})
        # Top-left and bottom-right are distinct positions, not resized copies.
        marked=np.zeros((80,100,3),dtype=np.uint8);marked[0,0]=[1,0,0];marked[-1,-1]=[0,1,0]
        corners=detail_quadrants(Image.fromarray(marked),ratio=.75)
        self.assertEqual(np.asarray(corners[0])[0,0,0],1)
        self.assertEqual(np.asarray(corners[-1])[-1,-1,1],1)
