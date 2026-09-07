import unittest
import numpy as np
from src.mesh_geometry_v2 import mesh_geometry_v2


def cube():
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],float)
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return v,f


class MeshGeometryV2Tests(unittest.TestCase):
    def test_cube_translation_scale_reverse(self):
        v,f=cube();r=mesh_geometry_v2(v,f);self.assertAlmostEqual(r['geom2_normalized_area'],6);self.assertAlmostEqual(r['geom2_normalized_abs_enclosed_volume'],1)
        q=mesh_geometry_v2(v*37+np.array([1000,-300,9]),f,chunk_size=3)
        for k in r:np.testing.assert_allclose(r[k],q[k],atol=1e-12,equal_nan=True)
        rev=mesh_geometry_v2(v,f[:,::-1]);self.assertAlmostEqual(rev['geom2_normalized_signed_enclosed_volume'],-r['geom2_normalized_signed_enclosed_volume'])
        f=f.copy();f[0]=f[0,::-1];r=mesh_geometry_v2(v,f);self.assertEqual(r['geom2_orientation_conflict_edge_count'],3);self.assertEqual(r['geom2_closed_oriented_volume_available'],0)

    def test_open_nonmanifold_disconnected_and_guard(self):
        v,f=cube();r=mesh_geometry_v2(v,f[:2]);self.assertEqual(r['geom2_boundary_edge_count'],4);self.assertTrue(np.isnan(r['geom2_normalized_signed_enclosed_volume']))
        r=mesh_geometry_v2(v,np.r_[f,f[:1]]);self.assertGreater(r['geom2_nonmanifold_edge_count'],0);self.assertEqual(r['geom2_closed_oriented_volume_available'],0)
        r=mesh_geometry_v2(np.r_[v,v+[3,0,0]],np.r_[f,f+8]);self.assertEqual(r['geom2_components'],2)
        r=mesh_geometry_v2(v,f,max_topology_faces=3);self.assertEqual(r['geom2_topology_available'],0);self.assertAlmostEqual(r['geom2_normalized_area'],6)

    def test_pinched_vertex_is_not_manifold(self):
        v,f=cube();v2=v+1;v2[0]=v[6];vv=np.r_[v,v2[1:]];map2=np.r_[6,np.arange(8,15)];r=mesh_geometry_v2(vv,np.r_[f,map2[f]])
        self.assertEqual(r['geom2_nonmanifold_edge_count'],0);self.assertEqual(r['geom2_nonmanifold_vertex_count'],1);self.assertEqual(r['geom2_closed_oriented_volume_available'],0)

    def test_invalid_not_silently_coerced(self):
        v,f=cube();bad=np.r_[f.astype(float),[[0,.5,2],[0,np.nan,1],[-1,1,2],[0,1,99]]];r=mesh_geometry_v2(v,bad)
        self.assertEqual(r['geom2_invalid_face_count'],4);self.assertEqual(r['geom2_fractional_face_count'],1);self.assertEqual(r['geom2_nonfinite_face_count'],1);self.assertEqual(r['geom2_closed_oriented_volume_available'],0)
        v[0,0]=np.nan;r=mesh_geometry_v2(v,f);self.assertEqual(r['geom2_nonfinite_vertex_count'],1);self.assertGreater(r['geom2_invalid_face_count'],0)

    def test_torus_over_legacy_face_cap(self):
        n=256;u,w=np.meshgrid(np.arange(n)*2*np.pi/n,np.arange(n)*2*np.pi/n,indexing='ij');v=np.stack([(2+.5*np.cos(w))*np.cos(u),(2+.5*np.cos(w))*np.sin(u),.5*np.sin(w)],-1).reshape(-1,3)
        i,j=np.meshgrid(np.arange(n),np.arange(n),indexing='ij');a=(i*n+j).ravel();b=(((i+1)%n)*n+j).ravel();c=(((i+1)%n)*n+(j+1)%n).ravel();d=(i*n+(j+1)%n).ravel();f=np.r_[np.stack([a,b,c],1),np.stack([a,c,d],1)]
        self.assertGreater(len(f),120000);r=mesh_geometry_v2(v,f,chunk_size=8192);self.assertEqual(r['geom2_topology_face_count'],len(f));self.assertEqual(r['geom2_boundary_edge_count'],0);self.assertEqual(r['geom2_euler_characteristic'],0);self.assertEqual(r['geom2_closed_oriented_volume_available'],1)
        expected=2*np.pi**2*2*.5**2/5**3;self.assertAlmostEqual(r['geom2_normalized_abs_enclosed_volume'],expected,delta=expected*.001)
