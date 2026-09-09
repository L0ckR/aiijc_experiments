import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(c):
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 d={};arrays={}
 for oid,p in c['meshes'].items():
  with np.load(p,allow_pickle=False) as z:
   v=z['vertices'];f=z['faces'];a=np.asarray(v,dtype=np.float64);arrays[oid]=(v.copy(),f.copy());d[oid]={'path':p,'sha256':sha(p),'keys':list(z.files),'vertices_shape':list(v.shape),'faces_shape':list(f.shape),'vertex_dtype':str(v.dtype),'face_dtype':str(f.dtype),'finite_vertices':bool(np.isfinite(a).all()),'bbox_min':a.min(0).tolist(),'bbox_max':a.max(0).tolist()}
 pairs=[]
 for a,b in c['pairs']:
  va,fa=arrays[a];vb,fb=arrays[b];pairs.append({'a':a,'b':b,'vertices_equal':bool(np.array_equal(va,vb)),'faces_equal':bool(np.array_equal(fa,fb)),'vertices_maxabs_same_order':float(np.max(np.abs(va.astype(float)-vb.astype(float)))) if va.shape==vb.shape else None,'caveat':'Exact stored-array comparison only; no vertex permutation, rigid alignment or topology equivalence certificate.'})
 Path(c['output']).write_text(json.dumps({'meshes':d,'pairs':pairs,'input_sha256':c['input_sha256']},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(json.loads(Path(p.parse_args().config).read_text()))
