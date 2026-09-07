import unittest
import numpy as np
from scripts.screen_feature_ideas import fill_inactive_geometry


class TestInactiveGeometry(unittest.TestCase):
    def test_preserves_selected_columns_and_width(self):
        x=np.array([[1.,0,2,0],[3,0,4,0]])
        y,slots=fill_inactive_geometry(x,['a','b','c','d'],{'a','c'},np.array([[5],[6]]))
        self.assertEqual(slots,[1]);self.assertEqual(y.shape,x.shape)
        np.testing.assert_equal(y[:,[0,2,3]],x[:,[0,2,3]])
        np.testing.assert_equal(x[:,1],0)
        z,_=fill_inactive_geometry(x,['a','b','c','d'],{'a','c'},np.zeros((2,1)))
        np.testing.assert_equal(z,x)

    def test_rejects_insufficient_slots(self):
        with self.assertRaises(ValueError):fill_inactive_geometry(np.ones((2,1)),['a'],{'a'},np.ones((2,1)))
