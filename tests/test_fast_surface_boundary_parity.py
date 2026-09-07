import numpy as np
from src.surface_boundary_features import features as slow
from src.fast_surface_boundary_features import features as fast
cases=[]
v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]],float);cases.append((v,np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])))
v=np.c_[np.array([[0,0],[1,0],[1,1],[0,1.]]),np.zeros(4)];cases.append((v,np.array([[0,1,2],[0,2,3]])))
v=np.array([[0,0,0],[1,0,0],[0,1,0],[3,0,0],[5,0,0],[3,2,0]],float);cases.append((v,np.array([[0,1,2],[3,4,5]])))
for v,f in cases:
 assert np.allclose(slow(v,f),fast(v,f),atol=1e-6)
