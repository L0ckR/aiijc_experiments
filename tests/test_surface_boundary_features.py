import unittest
import numpy as np
from src.surface_boundary_features import features, feature_names

class SurfaceBoundaryTests(unittest.TestCase):
    def test_closed_tetra_and_flipped_patch(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]],float)
        f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
        self.assertEqual(features(v,f)[0],0)
        self.assertEqual(features(v,f)[9],0)
        f[1]=f[1,::-1]
        self.assertGreater(features(v,f)[9],0)

    def test_open_plane_loop_and_length_fraction(self):
        v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0.]],float)
        f=np.array([[0,1,2],[0,2,3]])
        z=features(v,f)
        self.assertEqual(len(z),20)
        self.assertEqual(len(feature_names()),20)
        self.assertEqual(z[0],4)
        self.assertEqual(z[4],1)
        self.assertAlmostEqual(z[14],4/(4+np.sqrt(2)),places=6)
        self.assertEqual(z[19],1)
        for weld in [False,True]:
            np.testing.assert_allclose(features(v,f,weld)[14:],features(v*13+42,f,weld)[14:],atol=1e-6)

    def test_edge_owners_produce_correct_area_components(self):
        v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[4,0,0],[8,0,0],[4,2,0.]],float)
        f=np.array([[0,1,2],[0,2,3],[4,5,6]])
        z=features(v,f)
        self.assertEqual(z[10],2)
        self.assertAlmostEqual(z[11],.8,places=6)

if __name__=='__main__':unittest.main()
