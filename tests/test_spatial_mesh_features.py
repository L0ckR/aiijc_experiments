import unittest
import numpy as np
from src.spatial_mesh_features import spatial_mesh_features


class SpatialMeshTest(unittest.TestCase):
    def test_normalization_translation_scale_and_empty(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        f=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        a=spatial_mesh_features(v,f)
        np.testing.assert_allclose(a,spatial_mesh_features(v*2+4,f))
        self.assertEqual(a.shape,(1152,))
        for part in (a[:64],a[64:128],a[128:640],a[640:]):self.assertAlmostEqual(float(part.sum()),1)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(spatial_mesh_features(v,np.empty((0,3),int)),0)
        with self.assertRaises(ValueError):spatial_mesh_features(v,np.array([[0,1,9]]))
