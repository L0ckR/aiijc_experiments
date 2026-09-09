import argparse,hashlib,json
from pathlib import Path
import numpy as np
from src.stat_features_v2 import mesh_statistics_v2
from canonical_order_r02 import canonical_order
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);q=a.parse_args();c=json.load(open(q.config));out=Path(c['output'])
 if out.exists():raise FileExistsError(out)
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError(p)
 ids=[x['item_id'] for x in json.load(open(c['fixed16']))['records']];rows=[];vectors=[]
 for item in ids:
  with np.load(Path(c['mesh_dir'])/(item+'.npz'),allow_pickle=False) as z:v,f=z['vertices'],z['faces']
  rng=np.random.default_rng(c['seed']);p=rng.permutation(len(v));inv=np.empty(len(v),int);inv[p]=np.arange(len(v));vp=v[p];fp=inv[f[rng.permutation(len(f))]]
  a0=mesh_statistics_v2(v,f,c['seed']);a1=mesh_statistics_v2(vp,fp,c['seed']);cv,cf=canonical_order(v,f);cpv,cpf=canonical_order(vp,fp);assert np.array_equal(cv,cpv) and np.array_equal(cv[cf],cpv[cpf]), 'canonical geometry mismatch';b0=mesh_statistics_v2(cv,cf,c['seed']);b1=mesh_statistics_v2(cpv,cpf,c['seed']);keys=sorted(set(a0)&set(a1)&set(b0)&set(b1));vectors.append(([a0[k] for k in keys],[a1[k] for k in keys],[b0[k] for k in keys],[b1[k] for k in keys]));rows.append({'item_id':item,'v2_raw_order_max_abs':float(max(abs(a0[k]-a1[k]) for k in keys)),'v2_canonical_order_max_abs':float(max(abs(b0[k]-b1[k]) for k in keys)),'keys':len(keys)})
 out.mkdir(parents=True);np.savez_compressed(out/'vectors.npz',item_id=np.array(ids,dtype='U'),columns=np.array(keys,dtype='U'),vectors=np.array(vectors));(out/'results.json').write_text(json.dumps({'status':'completed','records':rows,'max_raw':max(x['v2_raw_order_max_abs'] for x in rows),'max_canonical':max(x['v2_canonical_order_max_abs'] for x in rows),'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(q.config)}},indent=2)+'\n')
if __name__=='__main__':main()
