import numpy as np
def canonical_order(vertices,faces):
 v=np.asarray(vertices);f=np.asarray(faces)
 # lexicographic vertex order; duplicate coordinate rows retain multiplicity.
 perm=np.lexsort((v[:,2],v[:,1],v[:,0]));inv=np.empty(len(v),int);inv[perm]=np.arange(len(v));vr=v[perm];fr=inv[f]
 # Sort faces by unordered coordinate triples while retaining each remapped row's winding.
 key=np.sort(fr,axis=1);order=np.lexsort((key[:,2],key[:,1],key[:,0]));return vr,fr[order]
