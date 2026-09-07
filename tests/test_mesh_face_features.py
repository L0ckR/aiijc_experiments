import unittest
import numpy as np


class MeshFaceFeatureTest(unittest.TestCase):
    def test_faces_are_normalized_finite_and_have_local_neighbors(self):
        from src.mesh_face_features import prepare_meshnet_faces
        vertices=np.asarray([[0,0,0],[2,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
        faces=np.asarray([[0,1,2],[0,1,3],[0,2,3],[1,2,3]],dtype=np.int64)
        centers,corners,normals,neighbors=prepare_meshnet_faces(vertices,faces,count=16,seed=42)
        self.assertEqual(centers.shape,(3,16));self.assertEqual(corners.shape,(9,16))
        self.assertEqual(normals.shape,(3,16));self.assertEqual(neighbors.shape,(16,3))
        self.assertTrue(np.isfinite(np.concatenate([centers,corners,normals])).all())
        self.assertTrue(((neighbors>=0)&(neighbors<16)).all())
        self.assertLessEqual(np.abs(corners).max(),2.01)

    def test_degenerate_mesh_is_rejected(self):
        from src.mesh_face_features import prepare_meshnet_faces
        with self.assertRaises(ValueError):
            prepare_meshnet_faces(np.zeros((3,3)),np.asarray([[0,1,2]]),count=8)
