import unittest
import numpy as np
from scripts.screen_knn import vote


class KnnTest(unittest.TestCase):
    def test_nearest_exact_vector_and_multilabel_votes(self):
        x=np.eye(3,dtype=np.float32);y=np.array([[1,0],[0,1],[1,1]],dtype=np.float32)
        np.testing.assert_allclose(vote(x,y,x,k=1),y)
        result=vote(x,y,x,k=3)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(((result>=0)&(result<=1)).all())
        with self.assertRaises(ValueError):vote(x,y,x,k=4)
