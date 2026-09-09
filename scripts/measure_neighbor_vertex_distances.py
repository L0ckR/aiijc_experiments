"""Bounded, label-blind symmetric vertex-set distance; not a topology certificate."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text());start=time.monotonic()
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 vertices=[]
 for p in c['paths']:
  with np.load(p,allow_pickle=False) as z:v=z['vertices'].astype(np.float64)
  assert v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all();vertices.append(v)
 a,b=vertices;lo=np.minimum(a.min(0),b.min(0));hi=np.maximum(a.max(0),b.max(0));diag=float(np.linalg.norm(hi-lo));assert diag>0
 rows=[]
 for name,x,y in [('a_to_b',a,b),('b_to_a',b,a)]:
  d=cKDTree(y).query(x,k=1,workers=2)[0];dn=d/diag
  rows.append({'direction':name,'source_rows':len(x),'target_rows':len(y),'mean':float(d.mean()),'max':float(d.max()),'mean_normalized':float(dn.mean()),'max_normalized':float(dn.max()),'quantiles_normalized':{str(q):float(v) for q,v in zip(c['quantiles'],np.quantile(dn,c['quantiles']))},'exact_zero_count':int((d==0).sum())})
 result={'status':'completed','seconds':time.monotonic()-start,'common_bbox_diagonal':diag,'directions':rows,'protocol':'Raw coordinates; no alignment, rescaling per object, welding or sampling. Full vertex lists, bidirectional cKDTree exact k1, distances divided by common union bbox diagonal. Does not establish triangle connectivity, winding or surface equivalence.','input_sha256':c['input_sha256']};Path(c['output']).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
