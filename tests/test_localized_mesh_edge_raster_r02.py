import numpy as np
from src.localized_mesh_edge_raster import prepare_localized,render_localized
from src.flat_smooth_raster import canonical_bases
from src.native_normal_raster import render_prepared

def test_open_triangle_and_shared_raster():
 v=np.array([[-1,-1,0],[1,-1,0],[0,1,0]],float);f=np.array([[0,1,2]])
 m,e,s=prepare_localized(v,f);assert s['boundary_edges']==3 and s['nonmanifold_edges']==0
 rgb,maps,mask,_=render_localized(m,e,np.eye(3),64)
 flat,sm,refmask=render_prepared(m,np.eye(3),64);assert np.array_equal(mask,refmask)
 from scripts.render_twelve_view_probe import shade
 assert np.array_equal(rgb,shade(flat,refmask))
 assert maps[...,1].sum()>0 and maps[...,0].sum()==0 and maps[...,2].sum()==0 and not maps[~mask].any()

def test_cube_exact_welding_dihedral_and_invariance():
 v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
 f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
 m,e,s=prepare_localized(v,f);assert s['boundary_edges']==0 and s['nonmanifold_edges']==0;assert np.isclose(s['max_dihedral_over_pi'],.5)
 m2,e2,s2=prepare_localized(v*9+np.array([5,2,-8]),f);assert np.allclose(m.vertices,m2.vertices) and np.array_equal(e,e2)
 _,maps,_,_=render_localized(m,e,canonical_bases()[0],64);assert maps[...,0].sum()>0 and not maps[...,1:].any()


def test_nonmanifold_and_occlusion():
 v=np.array([[-1,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]],float);f=np.array([[0,1,2],[1,0,3],[0,1,4]])
 m,e,s=prepare_localized(v,f);assert s['nonmanifold_edges']==1 and e[...,2].sum()==3
 # Behind triangle cannot change front maps; shared depth rejects hidden topology.
 v=np.array([[-1,-1,1],[1,-1,1],[0,1,1],[-.2,-.2,0],[.2,-.2,0],[0,.2,0]],float);f=np.array([[0,1,2],[3,4,5]])
 m,e,_=prepare_localized(v,f);rgb,a,mask,_=render_localized(m,e,np.eye(3),64);e[1]=1;rgb2,b,mask2,_=render_localized(m,e,np.eye(3),64);assert np.array_equal(a,b) and np.array_equal(rgb,rgb2)
