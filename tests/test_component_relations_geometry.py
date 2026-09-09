import numpy as np
from src.component_relations_geometry import decompose

def check_permutation(v,f):
 a,x=decompose(v,f);rng=np.random.default_rng(42);p=rng.permutation(len(v));inv=np.empty(len(v),int);inv[p]=np.arange(len(v));ff=inv[f[rng.permutation(len(f))]];b,y=decompose(v[p],ff)
 assert a==b
 for k in x:assert np.array_equal(x[k],y[k]),k
 return a,x

def test_seams_and_orphans():
 # Two triangles sharing coordinates but not stored indices; plus orphan and zero-area triangle.
 v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,0],[0,1,0],[2,2,2]],float);f=np.array([[0,1,2],[3,4,5],[0,0,1]])
 a,x=check_permutation(v,f);assert a['raw_surface_components']==2 and a['welded_surface_components']==1 and a['orphan_raw_vertices']==1 and a['zero_area_faces']==1

def test_disconnected_overflow():
 v=[];f=[]
 for k in range(11):
  t=len(v);scale=1+k/10;v.extend([[k*3,0,0],[k*3+scale,0,0],[k*3,scale,0]]);f.append([t,t+1,t+2])
 a,x=check_permutation(np.array(v,float),np.array(f));assert a['welded_surface_components']==11 and a['overflow_components']==3 and x['slot_valid'].all() and np.isclose(x['slot_area_fraction'].sum(),1)
