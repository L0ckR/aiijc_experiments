import numpy as np
from src.single19_triposg_preprocess import sample_raw_surface
def test_raw_surface_sampling_is_deterministic_and_preserves_face_normals():
 v=np.array([[0,0,0],[2,0,0],[0,1,0],[0,0,1]],float); f=np.array([[0,1,2],[0,1,3]],np.int32)
 a,ai,m=sample_raw_surface(v,f,'fixture'); b,bi,_=sample_raw_surface(v,f,'fixture')
 assert a.shape==(204800,6) and ai.shape==(8192,) and np.array_equal(a,b) and np.array_equal(ai,bi)
 assert np.allclose(np.linalg.norm(a[:,3:],axis=1),1) and m['no_repair']
