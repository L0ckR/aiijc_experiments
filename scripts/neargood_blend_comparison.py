"""Fold-2 matched fixed-blend comparison of old and near-good SigLIP OOF."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,ids):
 d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id');cols=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or not set(ids).issubset(set(d.index)) or d.columns.tolist()!=cols:raise ValueError('ID/target contract '+p)
 a=d.loc[ids,cols].to_numpy(float)
 if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('probability contract '+p)
 return a
def calibrate(y,pc,ph):
 a,r,t,_=optimize_quality_blend(y,pc);return (enforce_quality_consistency(ph,a,r)>=t).astype(np.int8),{'alpha':a,'rule':r,'thresholds':t.tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cp=Path(a.config);c=json.loads(cp.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError(out/'results.json')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');near=pd.read_csv(c['near_siglip'],dtype={'item_id':str}).set_index('item_id');ids=near.index
 if not ids.is_unique or len(ids)!=c['expected_rows'] or not (folds.loc[ids,'fold']==2).all():raise ValueError('near-good fold2 ID contract')
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);old=load(c['old_siglip'],ids);dino=load(c['dino'],ids);stat=load(c['stat'],ids);near=load(c['near_siglip'],ids)
 def mix(sig):
  p=.45*sig+.45*dino+.10*stat;p[:,-1]=.5*sig[:,-1]+.5*dino[:,-1];return p
 probs={'old_siglip':mix(old),'near_good_siglip':mix(near)};pred={k:np.zeros_like(y) for k in probs};rec=[];coverage=np.zeros(len(ids),int)
 for outer,(train,held) in enumerate(calibration_splits(y)):
  coverage[held]+=1
  for name,p in probs.items():
   b,r=calibrate(y[train],p[train],p[held]);pred[name][held]=b;rec.append({'outer':outer,'method':name,'calibration':r,'metrics':competition_score(y[held],b)})
 if not (coverage==1).all():raise RuntimeError('3way held coverage')
 pooled=[]
 for name,b in pred.items():
  m=competition_score(y,b);pre,re,f1,sup=precision_recall_fscore_support(y,b,average=None,zero_division=0);pooled.append({'name':name,'metrics':m,'per_label':{t:{'f1':float(f1[j]),'precision':float(pre[j]),'recall':float(re[j]),'support':int(sup[j])} for j,t in enumerate(TARGET_COLUMNS)}})
 rng=np.random.default_rng(20260907);delta=[]
 for _ in range(1000):
  ix=rng.integers(0,len(y),len(y));delta.append(competition_score(y[ix],pred['near_good_siglip'][ix])['score']-competition_score(y[ix],pred['old_siglip'][ix])['score'])
 r={'rows':len(ids),'fold':2,'alignment':{'old_siglip_rows':len(old),'near_good_rows':len(near),'dino_rows':len(dino),'stat_rows':len(stat),'exact_ids':True,'targets':TARGET_COLUMNS},'pooled':pooled,'delta_near_minus_old':competition_score(y,pred['near_good_siglip'])['score']-competition_score(y,pred['old_siglip'])['score'],'conditional_bootstrap95':np.quantile(delta,[.025,.975]).tolist(),'per_partition':rec,'source_sha256':{k:sha(c[k]) for k in ('old_siglip','near_siglip','dino','stat','labels','folds')},'config_sha256':sha(cp),'script_sha256':sha(__file__),'note':'Matched fold2 descriptive comparison. Both arms use fixed weights: defects .45 SigLIP+.45 DINO+.10 stat; quality .5 SigLIP+.5 DINO, and calibrate independently only on the complementary two calibration partitions. Old queue SigLIP uses epoch2 for fold2; near-good source is epoch1, so this is not a causal attribution solely to near-good weighting.'}
 np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),y=y,old_siglip=pred['old_siglip'],near_good_siglip=pred['near_good_siglip']);(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'pooled':[(x['name'],x['metrics']) for x in pooled],'delta':r['delta_near_minus_old'],'ci':r['conditional_bootstrap95']},indent=2))
if __name__=='__main__':main()
