import unittest
import numpy as np


class OpenShapePointPreparationTest(unittest.TestCase):
    def test_area_sampled_points_are_deterministic_normalized_and_have_neutral_rgb(self):
        from src.openshape_features import prepare_openshape_points
        vertices=np.asarray([[0,0,0],[2,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
        faces=np.asarray([[0,1,2],[0,1,3],[0,2,3],[1,2,3]],dtype=np.int64)
        a=prepare_openshape_points(vertices,faces,count=512,seed=11)
        b=prepare_openshape_points(vertices,faces,count=512,seed=11)
        self.assertEqual(a.shape,(6,512))
        self.assertEqual(a.dtype,np.float32)
        self.assertTrue(np.isfinite(a).all())
        self.assertLessEqual(np.linalg.norm(a[:3],axis=0).max(),1.00001)
        np.testing.assert_allclose(a[:3].mean(axis=1),0,atol=3e-2)
        np.testing.assert_allclose(a[3:],.4)
        np.testing.assert_array_equal(a,b)

    def test_degenerate_mesh_is_rejected(self):
        from src.openshape_features import prepare_openshape_points
        vertices=np.zeros((3,3),dtype=np.float32)
        faces=np.asarray([[0,1,2]],dtype=np.int64)
        with self.assertRaises(ValueError):
            prepare_openshape_points(vertices,faces,count=32)
