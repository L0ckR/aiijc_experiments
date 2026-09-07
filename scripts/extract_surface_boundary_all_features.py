#!/usr/bin/env python3
"""Label-blind all-ID Surface40 cache with recomputed known16 and resumable hash gates."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,os,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
import numpy as np,pandas as pd
from src.fast_surface_boundary_features import features,feature_names
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def calc(arg):
 item,root=arg
 with np.load(Path(root)/(item+'.npz'),allow_pickle=False) as z:return item,np.r_[features(z['vertices'],z['faces']),features(z['vertices'],z['faces'],True)]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);known=np.load(c['known_cache'],allow_pickle=False);known_ids=known['item_id'].astype(str);known_x=known['features'];geo=np.load(c['geometry_all'],allow_pickle=False);train_ids=geo['item_id'].astype(str);test_ids=pd.read_csv(c['test_csv'],dtype={'item_id':str})['item_id'].to_numpy(str);disk={p.stem for p in Path(c['test_root']).glob('*.npz')}
 if set(test_ids)!=disk or len(test_ids)!=669 or len(set(test_ids))!=669:raise ValueError('test.csv/NPZ set mismatch')
 ids=np.r_[train_ids,test_ids]; hashes={k:sha(c[k]) for k in ('known_cache','geometry_all','test_csv')};hashes.update({'runner':sha(__file__),'helper':sha('src/fast_surface_boundary_features.py'),'config':sha(a.config)})
 if len(ids)!=9633 or len(set(ids))!=len(ids) or known_x.shape!=(3074,40):raise ValueError('ID/cache contract')
 # Recompute, not merely copy, frozen-helper known16 gate.
 check=[calc((i,c['train_root']))[1] for i in known_ids[:16]]
 if not np.array_equal(np.asarray(check),known_x[:16]):raise RuntimeError('known16 recomputation is not bit-exact')
 out.mkdir(parents=True);progress=out/'progress.json';array_path=out/'features.npy';done_path=out/'done.npy';pos={k:i for i,k in enumerate(ids)}
 if progress.exists():
  old=json.loads(progress.read_text());
  if old.get('hashes')!=hashes or old.get('ids_sha256')!=hashlib.sha256('\n'.join(ids).encode()).hexdigest():raise ValueError('resume inputs changed')
  x=np.load(array_path,mmap_mode='r+');done=np.load(done_path,mmap_mode='r+')
 else:
  x=np.lib.format.open_memmap(array_path,mode='w+',dtype=np.float32,shape=(len(ids),40));x[:]=np.nan;x[[pos[k] for k in known_ids]]=known_x;x.flush();done=np.zeros(len(ids),np.uint8);done[[pos[k] for k in known_ids]]=1;np.save(done_path,done);done=np.load(done_path,mmap_mode='r+');progress.write_text(json.dumps({'status':'running','hashes':hashes,'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'known16_bit_exact':True},indent=2)+'\n')
 todo=[i for i in ids if not done[pos[i]]];start=time.monotonic()
 try:
  with concurrent.futures.ProcessPoolExecutor(c['workers']) as ex:
   for n,(item,row) in enumerate(ex.map(calc,[(i,c['train_root'] if i in set(train_ids) else c['test_root']) for i in todo]),1):
    x[pos[item]]=row;done[pos[item]]=1
    if n%32==0:x.flush();done.flush();progress.write_text(json.dumps({'status':'running','done':int(done.sum()),'hashes':hashes},indent=2)+'\n')
 except Exception as e:
  progress.write_text(json.dumps({'status':'failed','failure_id':todo[n-1] if 'n' in locals() else None,'error_type':type(e).__name__,'hashes':hashes},indent=2)+'\n');raise
 x.flush();done.flush()
 if not done.all() or not np.isfinite(x).all() or not np.array_equal(x[[pos[k] for k in known_ids]],known_x):raise RuntimeError('final finite/known3074 gate')
 np.savez_compressed(out/'features_all.npz',item_id=ids,features=np.asarray(x),names=np.asarray(feature_names('raw_')+feature_names('welded_')),known3074_mask=np.isin(ids,known_ids));result={'rows':9633,'train_rows':8964,'test_rows':669,'columns':40,'labels_read':False,'known16_recomputed_bit_exact':True,'known3074_reused_bit_exact':True,'seconds':time.monotonic()-start,'hashes':hashes};(out/'complete.json').write_text(json.dumps(result,indent=2)+'\n');progress.write_text(json.dumps({'status':'completed',**result},indent=2)+'\n')
if __name__=='__main__':main()
