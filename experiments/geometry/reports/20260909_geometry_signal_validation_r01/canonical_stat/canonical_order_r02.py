import numpy as np
def canonical_order(vertices,faces):
 v=np.asarray(vertices);f=np.asarray(faces);perm=np.lexsort((v[:,2],v[:,1],v[:,0]));inv=np.empty(len(v),int);inv[perm]=np.arange(len(v));vr=v[perm];fr=inv[f]
 # Key only orders face rows; rows retain their original cyclic order/winding.
 corners=vr[fr]; key=np.sort(corners,axis=1).reshape(len(fr),9)
 order=np.lexsort(tuple(key[:,i] for i in range(8,-1,-1)))
 return vr,fr[order]
