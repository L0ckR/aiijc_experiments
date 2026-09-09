import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from src.stat_features import mesh_statistics
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);q=a.parse_args();c=json.load(open(q.config));out=Path(c['output'])
 if out.exists():raise FileExistsError(out)
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('hash '+p)
 rows=[]
 for p in sorted((Path(c['mesh_dir'])).glob('*.npz')):
  with np.load(p,allow_pickle=False) as z:n=len(z['faces'])
  if n>c['face_threshold']:rows.append((hashlib.sha256(p.stem.encode()).hexdigest(),p.stem,n))
 chosen=sorted(rows)[:c['count']]
 if len(chosen)!=c['count']:raise ValueError('insufficient large meshes')
 cache=pd.read_csv(c['stat_csv'],dtype={'item_id':str}).set_index('item_id')
 rec=[]
 for _,item,n in chosen:
  with np.load(Path(c['mesh_dir'])/(item+'.npz'),allow_pickle=False) as z:v=z['vertices'];f=z['faces']
  base=mesh_statistics(v,f,seed=c['seed']);rng=np.random.default_rng(c['seed']);vp=v[rng.permutation(len(v))];old_to_new=np.empty(len(v),int);old_to_new[rng.permutation(len(v))]=np.arange(len(v))
  # Correct vertex permutation mapping and independently reorder faces.
  perm=rng.permutation(len(v));vp=v[perm];inv=np.empty(len(v),int);inv[perm]=np.arange(len(v));fp=inv[f[rng.permutation(len(f))]]
  got=mesh_statistics(vp,fp,seed=c['seed']);keys=sorted(set(base)&set(got));delta=max(abs(float(base[k])-float(got[k])) for k in keys if np.isfinite(base[k]) and np.isfinite(got[k]))
  known={k:float(cache.loc[item,k]) for k in keys if k in cache and np.isfinite(cache.loc[item,k])};par=max([abs(float(base[k])-x) for k,x in known.items()] or [float('nan')])
  rec.append({'item_id':item,'faces':n,'feature_keys':len(keys),'permutation_max_abs':delta,'cache_parity_max_abs':par,'tri_sampled':base.get('tri_sampled')})
 out.mkdir(parents=True);(out/'results.json').write_text(json.dumps({'status':'completed','selection':'first 16 SHA256(item_id) among train meshes with faces > threshold; labels not read','records':rec,'max_permutation_abs':max(x['permutation_max_abs'] for x in rec),'max_cache_parity_abs':max(x['cache_parity_max_abs'] for x in rec),'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(q.config)}},indent=2)+'\n')
if __name__=='__main__':main()
