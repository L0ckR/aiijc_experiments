"""Corrected saved-prediction screen using the actual stat10/LB baseline semantics."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency,optimize_thresholds
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lg(p):
 p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))
def cal(y,pc,ph):
 best=None
 for rule in ("product","max"):
  for alpha in np.linspace(0,1,21):
   z=enforce_quality_consistency(pc,float(alpha),rule);t=optimize_thresholds(y,z);r=(competition_score(y,z>=t)["score"],float(alpha),rule,t)
   if best is None or r[0]>best[0]:best=r
 _,a,r,t=best;return (enforce_quality_consistency(ph,a,r)>=t).astype(np.int8),{"alpha":a,"rule":r,"thresholds":t.tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cp=Path(a.config);c=json.loads(cp.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError(out/'results.json')
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=lab.index
 if not ids.is_unique or set(ids)!=set(folds.index):raise ValueError('label/fold ID mismatch')
 arrays=[];align={}
 for s in c['sources']:
  d=pd.read_csv(s['path'],dtype={'item_id':str}).set_index('item_id');cols=['p_'+z for z in TARGET_COLUMNS]
  if not d.index.is_unique or set(d.index)!=set(ids) or d.columns.tolist()!=cols:raise ValueError('source contract '+s['path'])
  z=d.loc[ids,cols].to_numpy(float)
  if not np.isfinite(z).all() or z.min()<0 or z.max()>1:raise ValueError('invalid '+s['path'])
  arrays.append(z);align[s['name']]={'rows':len(d),'exact_order':bool(np.array_equal(d.loc[ids].index.to_numpy(),ids.to_numpy()))}
 p=np.stack(arrays,2);y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
 # Exact stat10 / LB semantics: stat augments defects only, and quality is 50/50 SigLIP+DINO.
 base=.45*p[:,:,0]+.45*p[:,:,1]+.10*p[:,:,2];base[:,-1]=.5*p[:,-1,0]+.5*p[:,-1,1]
 methods={'baseline_best':None,'same_label_3source':3,'same_label_7source':7};preds={f'{n}_s{s}':np.zeros_like(y) for n in methods for s in c['seeds']};records=[];splits={}
 for outer,(otr,held) in enumerate(calibration_splits(y)):
  for seed in c['seeds']:
   fit,ca=train_test_split(otr,train_size=.7,random_state=seed,stratify=y[otr,-1])
   if set(fit)&set(ca) or set(fit)&set(held) or set(ca)&set(held):raise RuntimeError('split overlap')
   for n,v in [('fit',fit),('cal',ca),('held',held)]:splits[f'o{outer}_s{seed}_{n}']=v
   z,r=cal(y[ca],base[ca],base[held]);preds[f'baseline_best_s{seed}'][held]=z;records.append({'method':'baseline_best','outer':outer,'seed':seed,'calibration':r,'metrics':competition_score(y[held],z)})
   for name,width in [('same_label_3source',3),('same_label_7source',7)]:
    pc=np.empty((len(ca),11));ph=np.empty((len(held),11))
    for j in range(11):
     m=LogisticRegression(C=.1,max_iter=2000,random_state=seed);m.fit(lg(p[fit,j,:width]),y[fit,j]);pc[:,j]=m.predict_proba(lg(p[ca,j,:width]))[:,1];ph[:,j]=m.predict_proba(lg(p[held,j,:width]))[:,1]
    z,r=cal(y[ca],pc,ph);preds[f'{name}_s{seed}'][held]=z;records.append({'method':name,'outer':outer,'seed':seed,'calibration':r,'metrics':competition_score(y[held],z)})
 pooled=[]
 for name,z in preds.items():
  seed=int(name.rsplit('_s',1)[1]);met=competition_score(y,z);_,_,f1,support=precision_recall_fscore_support(y,z,average=None,zero_division=0)
  pooled.append({'name':name,'metrics':met,'delta_vs_best_baseline':met['score']-competition_score(y,preds[f'baseline_best_s{seed}'])['score'],'per_label':{t:{'f1':float(f1[j]),'support':int(support[j])} for j,t in enumerate(TARGET_COLUMNS)}})
 rng=np.random.default_rng(20260907);comparisons=[]
 for name in preds:
  if name.startswith('baseline_best'):continue
  seed=int(name.rsplit('_s',1)[1]);ref=preds[f'baseline_best_s{seed}'];d=[]
  for _ in range(500):
   ix=rng.integers(0,len(y),len(y));d.append(competition_score(y[ix],preds[name][ix])['score']-competition_score(y[ix],ref[ix])['score'])
  comparisons.append({'name':name,'delta_vs_best_baseline':competition_score(y,preds[name])['score']-competition_score(y,ref)['score'],'conditional_bootstrap95':np.quantile(d,[.025,.975]).tolist()})
 # Direct seven-versus-three control removes the effect of changing from fixed baseline to learned blending.
 direct=[]
 for seed in c['seeds']:
  d=[];a7=preds[f'same_label_7source_s{seed}'];a3=preds[f'same_label_3source_s{seed}']
  for _ in range(500):
   ix=rng.integers(0,len(y),len(y));d.append(competition_score(y[ix],a7[ix])['score']-competition_score(y[ix],a3[ix])['score'])
  direct.append({'seed':seed,'delta_7source_minus_3source':competition_score(y,a7)['score']-competition_score(y,a3)['score'],'conditional_bootstrap95':np.quantile(d,[.025,.975]).tolist()})
 np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),y=y,**preds);np.savez_compressed(out/'splits.npz',**splits)
 result={'rows':len(ids),'alignment':align,'pooled':pooled,'comparisons_vs_best_baseline':comparisons,'direct_7source_minus_3source':direct,'per_partition':records,'source_sha256':{s['name']:sha(s['path']) for s in c['sources']},'config_sha256':sha(cp),'script_sha256':sha(__file__),'note':'Corrected control uses quality=.5 SigLIP+.5 DINO and defects=.45 SigLIP+.45 DINO+.1 stat. Fit/cal/held rows are disjoint; component OOF histories still make this descriptive, not independent validation.'}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({x['name']:x['metrics'] for x in pooled},indent=2))
if __name__=='__main__':main()
