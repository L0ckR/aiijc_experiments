import hashlib,json,argparse
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canon(path):
 with np.load(path,allow_pickle=False) as z:
  v=z['vertices'];f=z['faces'];assert np.isfinite(v).all() and np.array_equal(f,f.astype(np.int64)) and f.min()>=0 and f.max()<len(v)
  u,inv,count=np.unique(v,axis=0,return_inverse=True,return_counts=True);tri=inv[f.astype(np.int64)];un=np.sort(tri,axis=1);un=un[np.lexsort(un.T[::-1])];start=np.argmin(tri,axis=1);oriented=np.take_along_axis(tri,(start[:,None]+np.arange(3))%3,axis=1);oriented=oriented[np.lexsort(oriented.T[::-1])];return u,count,un,oriented
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--config',required=True);c=json.loads(Path(a.parse_args().config).read_text())
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 x,y=[canon(p) for p in c['paths']];equal=[bool(np.array_equal(a,b)) for a,b in zip(x,y)];r={'status':'completed','exact_unique_coordinates_equal':equal[0],'vertex_multiplicity_equal':equal[1],'exact_unoriented_triangle_multiset_equal':equal[0] and equal[2],'exact_oriented_triangle_multiset_equal':equal[0] and equal[3],'unique_vertices':[len(a[0]) for a in (x,y)],'triangles':[len(a[2]) for a in (x,y)],'protocol':'Exact float coordinate welding and canonical triangle multiplicity; cyclic rotations preserve orientation. No tolerance, transforms or label reads.','input_sha256':c['input_sha256']};Path(c['output']).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
