import unittest
from pathlib import Path
import numpy as np
from src.single19_ptv3_cpu import surface_samples,voxel_adapter,patch_attention

SOURCE=Path(__file__).resolve().parents[1]/'reports/single19_ptv3_candidate/metadata/pointcept__pointcept__datasets__transform.py'


class PTv3CPUTests(unittest.TestCase):
    def test_raw_surface_normals_and_rng_isolation(self):
        v=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,2],[2,1,0]])
        before=v.tobytes(),f.tobytes()
        xyz,n,_=surface_samples(v,f,'open',1000)
        a,s=voxel_adapter(xyz,n,'open',SOURCE)
        np.random.seed(923); expected=np.random.random(8)
        np.random.seed(923);b,t=voxel_adapter(xyz,n,'open',SOURCE)
        np.testing.assert_array_equal(np.random.random(8),expected)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(before,(v.tobytes(),f.tobytes()))
        self.assertTrue(np.all(a['feat'][:,:3]==0))
        self.assertEqual(set(n[:,2]),{-1.,1.})
        np.testing.assert_array_equal(a['feat'][:,3:],n[a['sample_index']])

    def test_grid_merges_thin_separated_surfaces(self):
        xyz=np.array([[0.,0,0],[.5,.5,.001],[.5,.5,.009],[1.,1.,1.]])
        normals=np.tile([0.,0,1.],(4,1))
        out,s=voxel_adapter(xyz,normals,'thin',SOURCE)
        self.assertEqual(s['surviving_voxels'],3)
        self.assertEqual(out['inverse'][1],out['inverse'][2])

    def test_metric_scale_and_bbox_override_are_not_equivalent(self):
        xyz=np.array([[0.,0,0],[.001,0,0],[.002,0,0],[.01,0,0]])
        n=np.tile([0.,0,1.],(4,1))
        _,a=voxel_adapter(xyz,n,'small',SOURCE,'metric')
        _,b=voxel_adapter(xyz,n,'small',SOURCE,'bbox_unit')
        self.assertLess(a['surviving_voxels'],b['surviving_voxels'])
        self.assertNotEqual(a['coordinate_divisor'],b['coordinate_divisor'])

    def test_depth_limit_and_invalid_normals(self):
        xyz=np.array([[0.,0,0],[2000.,0,0]])
        n=np.tile([0.,0,1.],(2,1))
        _,s=voxel_adapter(xyz,n,'huge',SOURCE)
        self.assertFalse(s['serialization_depth_supported'])
        with self.assertRaises(ValueError):voxel_adapter(xyz,n*0,'bad',SOURCE)

    def test_patch_change_is_semantic_and_same_patch_sdpa_agrees(self):
        import torch
        q=torch.zeros(2,1024,4);v=q.clone();v[:,:512]=1
        a=patch_attention(q,q,v,1024);b=patch_attention(q,q,v,128)
        torch.testing.assert_close(a,torch.full_like(a,.5))
        self.assertAlmostEqual(float((a-b).abs().max()),.5)
        gen=torch.Generator().manual_seed(42)
        q=torch.randn(2,128,16,generator=gen);k=torch.randn(2,128,16,generator=gen);v=torch.randn(2,128,16,generator=gen)
        torch.testing.assert_close(patch_attention(q,k,v,128),torch.nn.functional.scaled_dot_product_attention(q,k,v),atol=1e-6,rtol=1e-5)


if __name__=='__main__':unittest.main()
