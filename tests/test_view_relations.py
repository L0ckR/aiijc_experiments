import unittest
import numpy as np
from src.view_relations import view_relations

class RelationTest(unittest.TestCase):
    def test_identical_views_and_zero_vectors(self):
        x=np.ones((2,6,8),dtype=np.float32)
        y=view_relations(x)
        self.assertEqual(y.shape,(2,42))
        np.testing.assert_allclose(y[:,:15],1)
        np.testing.assert_allclose(y[:,21:36],1)
        np.testing.assert_array_equal(view_relations(np.zeros_like(x)),0)

    def test_pairwise_cosine_is_scale_invariant(self):
        x=np.random.default_rng(42).normal(size=(2,6,8)).astype(np.float32)
        a=view_relations(x);b=view_relations(x*3)
        np.testing.assert_allclose(a[:,:15],b[:,:15],atol=1e-6)
        np.testing.assert_allclose(a[:,21:36],b[:,21:36],atol=1e-6)
        self.assertFalse(np.allclose(a[:,15:21],b[:,15:21]))
        with self.assertRaises(ValueError):view_relations(x[:,:5])
