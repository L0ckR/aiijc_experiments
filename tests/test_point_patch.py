import unittest
import numpy as np
import torch
from src.point_patch_encoder import mesh_groups,PointPatchEncoder


class PointPatchTest(unittest.TestCase):
    def test_grouping_and_encoder(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        f=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
        a=mesh_groups(v,f)
        np.testing.assert_allclose(a,mesh_groups(v*2+3,f),atol=1e-6)
        self.assertEqual(a.shape,(64,32,3))
        model=PointPatchEncoder().eval()
        with torch.inference_mode():x=model(torch.from_numpy(a)[None])
        self.assertEqual(x.shape,(1,64,384))
        self.assertTrue(torch.isfinite(x).all())
        with self.assertRaises(ValueError):mesh_groups(v,np.array([[0,0,0]]))
