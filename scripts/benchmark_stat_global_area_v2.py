#!/usr/bin/env python3
"""Fixed matched CatBoost screen for legacy, zero, and global-area local blocks."""
from __future__ import annotations
import argparse, hashlib, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def probs(model,x):
 p=model.predict_proba(x);return np.asarray(p if not isinstance(p,list) else np.stack(p,1),np.float32)
def score(y,b): return competition_score(y,b)
def per_label(y,b,p):
 w=y[:,:10].sum(0);total=max(w.sum(),1);out={}
 for j,name in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],b[:,j],zero_division=0));out[name]={'f1':f,'AP':float(average_precision_score(y[:,j],p[:,j])),'support':int(y[:,j].sum()),'score_contribution':float(10*f if j==10 else 10*f*w[j]/total)}
 return out
def boot(y,a,b,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(1000):
  ix=rng.integers(0,len(y),len(y));d.append(score(y[ix],a[ix])['score']-score(y[ix],b[ix])['score'])
 return np.quantile(d,[.025,.975]).tolist()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);models=Path(c['models'])
 if (out/'results.json').exists() or models.exists():raise FileExistsError('fresh output')
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]);assert [len(m['parts'][x]['ids']) for x in ('train','calibration','screen')]==[1553,500,1021] and len(ids)==len(set(ids))
 legacy=pd.read_csv(c['legacy_stat'],dtype={'item_id':str}).set_index('item_id').loc[ids];y=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
 v=np.load(c['v2_cache'],allow_pickle=False);assert v['item_id'].astype(str).tolist()==ids and np.isfinite(v['features']).all();names=v['feature_names'].astype(str).tolist();canonical_local=sorted(x for x in names if x.startswith('local_'));assert len(canonical_local)==357 and len(set(canonical_local))==357
 numeric=[x for x in legacy if pd.api.types.is_numeric_dtype(legacy[x])];old_local=sorted(x for x in numeric if x.startswith('local_'));base=[x for x in numeric if not x.startswith('local_')];assert set(old_local)==set(canonical_local)
 tr=np.arange(1553);ca=np.arange(1553,2053);sc=np.arange(2053,3074)
 def impute(x):
  med=np.nanmedian(x[tr],axis=0);med[~np.isfinite(med)]=0.;return np.where(np.isfinite(x),x,med).astype(np.float32),med.astype(np.float64)
 base_x,base_med=impute(legacy[base].to_numpy(float));old_x,old_med=impute(legacy[canonical_local].to_numpy(float));new_x,new_med=impute(v['features'][:,[names.index(x) for x in canonical_local]])
 # The v2 point expression has harmless small-mesh floating roundoff. Keep the exact legacy local block where legacy did not face-cap (tri_sampled==0), so global-vs-legacy differs only on the predeclared affected rows.
 affected=legacy['tri_sampled'].to_numpy(float)>0
 new_x[~affected]=old_x[~affected]
 zero=np.zeros_like(old_x);arms={'no_local':np.column_stack([base_x,zero]),'legacy_local':np.column_stack([base_x,old_x]),'global_area_local':np.column_stack([base_x,new_x])};assert len({x.shape for x in arms.values()})==1
 out.mkdir(parents=True,exist_ok=True);models.mkdir();np.savez(out/'preprocessing.npz',training_ids=np.asarray(ids[:1553]),base_columns=np.asarray(base),local_columns=np.asarray(canonical_local),base_median=base_med,legacy_local_median=old_med,global_local_median=new_med,zero_local_median=np.zeros_like(old_med),affected_global_area_mask=affected.astype(np.uint8),local_width=np.asarray(357))
 records=[];saved={};start=time.monotonic()
 for seed in c['seeds']:
  for arm,x in arms.items():
   model=CatBoostClassifier(iterations=300,depth=6,learning_rate=.05,l2_leaf_reg=10,random_strength=.5,loss_function='MultiLogloss',random_seed=seed,thread_count=int(c['threads']),allow_writing_files=False,verbose=False)
   model.fit(x[tr],y[tr]);pcal=probs(model,x[ca]);recipe=fit_block_calibration_v2(y[ca],pcal,pcal[:,:10]);ps=probs(model,x[sc]);b=apply_block_calibration_v2(ps,ps[:,:10],recipe);path=models/f'{arm}_seed{seed}.cbm';model.save_model(path)
   rec={'seed':seed,'arm':arm,'metrics':score(y[sc],b),'per_label':per_label(y[sc],b,ps),'calibration':recipe,'training_ids':ids[:1553],'model_sha256':sha(path)};records.append(rec);saved[f'{arm}_cal_p_{seed}']=pcal;saved[f'{arm}_screen_p_{seed}']=ps;saved[f'{arm}_screen_b_{seed}']=b.astype(np.uint8);(out/'partial_results.json').write_text(json.dumps({'records':records},indent=2)+'\n')
 np.savez_compressed(out/'predictions.npz',item_id=np.asarray(ids[2053:]),labels=y[sc],**saved);paired=[]
 for seed in c['seeds']:
  for ref in ('legacy_local','no_local'):
   a1=saved[f'global_area_local_screen_b_{seed}'];a0=saved[f'{ref}_screen_b_{seed}'];paired.append({'seed':seed,'comparison':f'global_area_local_minus_{ref}','delta_score':score(y[sc],a1)['score']-score(y[sc],a0)['score'],'conditional_bootstrap1000_95':boot(y[sc],a1,a0,20260908+seed+(0 if ref=='legacy_local' else 100)),'changed_cells':int((a1!=a0).sum())})
 result={'status':'completed','records':records,'paired':paired,'source_sha256':{**{p:sha(p) for p in c['input_sha256']},'runner':sha(__file__),'config':sha(a.config),'preprocessing':sha(out/'preprocessing.npz')},'seconds':time.monotonic()-start,'protocol':'Three equal-width arms: identical legacy numeric nonlocal/render base plus 357 zero, legacy-local, or global-area-local columns. Global local features are used only where legacy tri_sampled=1; tri_sampled=0 rows retain exact legacy local values to exclude point-arithmetic roundoff. Fixed CatBoost300/depth6 and v2 separate block calibration on cal500 only.','limitations':['Screen reused development data; no HPO or test export.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
