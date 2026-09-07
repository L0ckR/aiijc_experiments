import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import optimize_thresholds, competition_score, enforce_quality_consistency
root=Path('.')
ydf=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')

def exact(y,p):
 out=[]
 for j in range(y.shape[1]):
  s=p[:,j]; t=y[:,j]
  if t.sum()==0: out.append(np.nextafter(s.max(),np.inf)); continue
  vals=np.unique(s)
  best_thr=vals[0];best=-1
  for thr in vals:
   pred=s>=thr;tp=(pred&t.astype(bool)).sum();fp=(pred&~t.astype(bool)).sum();fn=(~pred&t.astype(bool)).sum();f=2*tp/max(2*tp+fp+fn,1)
   if f>best:best=f;best_thr=thr
  out.append(best_thr)
 return np.array(out,dtype=p.dtype)
def one(name,y,calp,evalp=None,stored=None,evaly=None):
 old=optimize_thresholds(y,calp); ex=exact(y,calp)
 if stored is not None: old=np.asarray(stored)
 a=calp>=old;b=calp>=ex
 d={'name':name,'shape':list(calp.shape),'old_thresholds':old.tolist(),'exact_thresholds':ex.tolist(),'calibration_flips':int((a!=b).sum()),'calibration_score_old':competition_score(y,a),'calibration_score_exact':competition_score(y,b),'thresholds_at_clip_floor':int((old<=.001).sum()),'thresholds_at_clip_ceiling':int((old>=.999).sum())}
 if evalp is not None:
  ae=evalp>=old;be=evalp>=ex;d.update(eval_flips=int((ae!=be).sum()),eval_score_old=competition_score(evaly,ae) if evaly is not None else None,eval_score_exact=competition_score(evaly,be) if evaly is not None else None)
 return d
res=[]
for kind in ['siglip','dino']:
 path=Path(f'experiments/ensembles/reports/20260907_strong_full_oof_queue_r01/oof_{kind}.csv');df=pd.read_csv(path,dtype={'item_id':str}); cols=[f'p_OUTPUT:{x.split(":")[-1]}' for x in TARGET_COLUMNS]; p=df[cols].to_numpy();y=ydf.loc[df.item_id,TARGET_COLUMNS].to_numpy(int);res.append(one('full_oof_'+kind,y,p))
base=Path('experiments/siglip/reports/siglip_quality_rank_control');man=json.loads((base/'manifest.json').read_text())['parts'];ids=sum([man[k]['ids'] for k in ['train','calibration','screen']],[]);y=ydf.loc[ids,TARGET_COLUMNS].to_numpy(int)
for seed in [42,43]:
 z=np.load(base/f'selected_{seed}.npz');p=enforce_quality_consistency(z['probabilities'],float(z['alpha']),str(z['rule']));res.append(one(f'local_siglip_seed{seed}',y[1553:2053],p[1553:2053],p[2053:],z['thresholds'],y[2053:]))
z=np.load('experiments/image_backbones/reports/20260907_vlm_sft_packed_r01/base.npz');res.append(one('packed_sft_base',z['labels'][:500],z['probabilities'][:500],z['probabilities'][500:],z['thresholds'],z['labels'][500:]))
out={'status':'completed','method':'Exact thresholds are observed score values (>= semantics); no-positive uses nextafter(max,+inf). Compared with current float32 midpoint plus [0.001,0.999] clipping. OOF uses same labels diagnostically; local SigLIP uses fixed calibration500 and reports screen flips only.','sources':res}
Path('experiments/baseline_and_other/reports/20260907_probability_threshold_exactness_r01/results.json').write_text(json.dumps(out,indent=2)+'\n')
