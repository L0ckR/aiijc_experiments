import unittest
import numpy as np
from src.single19_fcgf_cpu import occupancy


class TestFCGFOccupancy(unittest.TestCase):
    def test_thin_layers_collapse_and_origin_not_removed(self):
        x=np.array([[.001,.001,.001],[.001,.001,.009],[.001,.001,.026]])
        d,s=occupancy(x)
        self.assertEqual(s['occupied_voxels'],2)
        self.assertEqual(s['near_origin_points'],2)
        self.assertEqual(s['near_origin_points_discarded_by_radius'],0)
        np.testing.assert_array_equal(d['counts'],[2,1])

    def test_negative_floor_and_fractional_translation(self):
        x=np.array([[-.001,0,0],[.001,0,0]])
        d,s=occupancy(x);e,t=occupancy(x+.002)
        self.assertEqual(s['occupied_voxels'],2)
        self.assertEqual(t['occupied_voxels'],1)
        np.testing.assert_array_equal(d['coords'][:,1],[-1,0])

    def test_determinism_inverse_and_permutation_occupancy(self):
        x=np.random.default_rng(1).normal(size=(1000,3))
        a,s=occupancy(x);np.random.seed(12);b,t=occupancy(x)
        self.assertEqual(s,t)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        c,_=occupancy(x[::-1]);np.testing.assert_array_equal(a['coords'],c['coords'])
        np.testing.assert_array_equal(a['coords'][a['inverse'],1:],np.floor(x/.025).astype(np.int32))
        np.testing.assert_array_equal(a['features'],1)

    def test_invalid_input_and_bbox_invariance(self):
        for x in [np.zeros((0,3)),np.full((2,3),np.nan),np.full((2,3),1e12)]:
            with self.assertRaises(ValueError):occupancy(x)
        with self.assertRaises(ValueError):occupancy(np.zeros((2,3)),voxel_size=0)
        x=np.array([[0,0,0],[1,2,3],[.4,.5,.6]])
        a,_=occupancy(x,'bbox_unit');b,_=occupancy(x*2+4,'bbox_unit')
        np.testing.assert_array_equal(a['coords'],b['coords'])

if __name__=='__main__':unittest.main()
