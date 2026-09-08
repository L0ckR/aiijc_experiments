#!/usr/bin/env python3
"""Label-blind all-ID global-area local cache with strict legacy unaffected copy."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.stat_features_v2 import mesh_statistics_v2
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def one(a):
 i,p,n,s=a
 with np.load(p,allow_pickle=False) as z:d=mesh_statistics_v2(z['vertices'],z['faces'],seed=s)
 x=np.asarray([d.get(k,np.nan) for k in n],np.float64)
 if not np.isfinite(x).all():raise ValueError(i)
 return i,x,sha(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);assert not (out/'complete.json').exists();out.mkdir(parents=True,exist_ok=True)
 for p,h in c['source_sha256'].items():assert sha(p)==h,p
 train=np.load(c['train_ids'],allow_pickle=False)['item_id'].astype(str);test=pd.read_csv(c['test_ids'],dtype=str).item_id.to_numpy(str);ids=np.r_[train,test];assert len(ids)==9633 and len(set(ids))==9633
 known=np.load(c['known_cache'],allow_pickle=False);known_ids=known['item_id'].astype(str);assert len(known_ids)==len(set(known_ids))==3074 and set(known_ids).issubset(set(train)) and known['features'].shape==(3074,487);ki={x:i for i,x in enumerate(known_ids)};names=known['feature_names'].astype(str).tolist();assert len(names)==487 and len(set(names))==487;local=[j for j,x in enumerate(names) if x.startswith('local_')];assert len(local)==357
 tr=pd.read_csv(c['train_stat'],dtype={'item_id':str}).set_index('item_id');te=pd.read_csv(c['test_stat'],dtype={'item_id':str}).set_index('item_id');legacy=pd.concat([tr.loc[train],te.loc[test]]);assert legacy.index.tolist()==ids.tolist() and legacy.mesh_sha256.notna().all()
 paths={p.stem:p for root in (c['train_root'],c['test_root']) for p in Path(root).glob('*.npz')};assert set(paths)==set(ids)
 # known16 content replay; full raw SHA identity is validated while jobs run.
 for i in known_ids:
  if sha(paths[i])!=legacy.at[i,'mesh_sha256']:raise ValueError('known raw SHA '+i)
 for i in known_ids[:16]:
  _,x,h=one((i,str(paths[i]),names,int(c['seed'])));assert np.array_equal(x,known['features'][ki[i]],equal_nan=True) and h==legacy.at[i,'mesh_sha256']
 result={i:known['features'][ki[i]].copy() for i in ki};todo=[i for i in ids if i not in ki];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=int(c['workers'])) as pool:
  for q,(i,x,h) in enumerate(pool.map(one,[(i,str(paths[i]),names,int(c['seed'])) for i in todo],chunksize=1),1):
   if h!=legacy.at[i,'mesh_sha256']:raise ValueError('raw SHA '+i)
   result[i]=x
   if q%32==0:(out/'progress.json').write_text(json.dumps({'done':q,'total':len(todo),'seconds':time.monotonic()-start})+'\n')
 x=np.vstack([result[i] for i in ids]);unaffected=legacy['tri_sampled'].to_numpy(float)==0
 x[np.ix_(unaffected,local)]=legacy.loc[ids,[names[j] for j in local]].to_numpy(float)[unaffected]
 assert np.isfinite(x).all();np.savez_compressed(out/'features_all.npz',item_id=ids,features=x,feature_names=np.asarray(names),unaffected_legacy_copy=unaffected.astype(np.uint8))
 r={'status':'PASS','rows':9633,'columns':len(names),'known16_exact':True,'known3074_reused':3074,'unaffected_legacy_copy_rows':int(unaffected.sum()),'labels_read':False,'seconds':time.monotonic()-start,'features_sha256':sha(out/'features_all.npz'),'source_sha256':c['source_sha256'],'runner_sha256':sha(__file__),'config_sha256':sha(a.config)};(out/'complete.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
