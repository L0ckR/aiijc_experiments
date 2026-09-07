import unittest
import numpy as np
from scripts.screen_feature_ideas import concatenate_encoders


class EncoderConcatenationTest(unittest.TestCase):
    def test_preserves_halves_views_and_source(self):
        a=np.broadcast_to(np.array([1,2,3,4]),(2,6,4)).copy()
        b=np.broadcast_to(np.array([5,6]),(2,6,2)).copy()
        result=concatenate_encoders(a,b)
        np.testing.assert_array_equal(result[0,0],[1,2,5,3,4,6])
        self.assertEqual(result.shape,(2,6,6))
        np.testing.assert_array_equal(a[0,0],[1,2,3,4])
        control=concatenate_encoders(np.zeros_like(a),b)
        self.assertEqual(control.shape,result.shape)
        np.testing.assert_array_equal(control[0,0],[0,0,5,0,0,6])
        with self.assertRaises(ValueError):concatenate_encoders(a,b[:1])
        with self.assertRaises(ValueError):concatenate_encoders(a,b[...,:1])
