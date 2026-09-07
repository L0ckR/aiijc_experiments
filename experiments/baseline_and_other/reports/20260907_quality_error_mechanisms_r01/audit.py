import json,hashlib,os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,average_precision_score,roc_auc_score
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import optimize_thresholds
os.environ['CUDA_VISIBLE_DEVICES']=''
D=Path('experiments/baseline_and_other/reports/20260907_quality_error_mechanisms_r01')
cfg=json.load(open(D/'config.json')); lab=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id'); ids=lab.index;y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);Y=y[:,-1]
arr=[]
for s in cfg['sources']:
 d=pd.read_csv(s['path'],dtype={'item_id':str}).set_index('item_id');arr.append(d.loc[ids,['p_'+x for x in TARGET_COLUMNS]].to_numpy(float))
p=np.stack(arr,2); eps=1e-5
lg=lambda x:np.log(np.clip(x,eps,1-eps)/(1-np.clip(x,eps,1-eps)))
def features(kind,ix):
 q=lg(p[ix,-1,:])
 if kind=='same7':return q
 # Only predicted inputs: per-source no-defect evidence, max and mean defect burden, plus cross-source disagreement.
 defects=p[ix,:-1,:]
 nd=np.prod(1-defects,axis=1);mx=defects.max(axis=1);mean=defects.mean(axis=1)
 return np.c_[q,lg(nd),lg(1-mx),lg(1-mean),q.mean(1),q.std(1),lg(nd).mean(1),lg(nd).std(1)]
records=[];pred={k:{s:np.zeros(len(Y),np.int8) for s in cfg['seeds']} for k in ['same7','defect_consistency']};prob={k:{s:np.zeros(len(Y)) for s in cfg['seeds']} for k in pred}
for outer,(otr,held) in enumerate(calibration_splits(y)):
 for seed in cfg['seeds']:
  fit,cal=train_test_split(otr,train_size=.7,random_state=seed,stratify=Y[otr])
  for kind in pred:
   m=LogisticRegression(C=.1,max_iter=2000,random_state=seed).fit(features(kind,fit),Y[fit]);pc=m.predict_proba(features(kind,cal))[:,1];ph=m.predict_proba(features(kind,held))[:,1];t=float(optimize_thresholds(Y[cal,None],pc[:,None])[0]);z=ph>=t;pred[kind][seed][held]=z;prob[kind][seed][held]=ph
   records.append({'outer':outer,'seed':seed,'method':kind,'fit_n':len(fit),'cal_n':len(cal),'held_n':len(held),'threshold':t,'held_f1':float(f1_score(Y[held],z)),'held_ap':float(average_precision_score(Y[held],ph))})
rng=np.random.default_rng(907);summary=[]
for seed in cfg['seeds']:
 for kind in pred:
  z=pred[kind][seed];summary.append({'seed':seed,'method':kind,'quality_f1':float(f1_score(Y,z)),'quality_score_contribution':float(10*f1_score(Y,z)),'ap':float(average_precision_score(Y,prob[kind][seed])),'auc':float(roc_auc_score(Y,prob[kind][seed]))})
 a=pred['defect_consistency'][seed];b=pred['same7'][seed];ds=[]
 for _ in range(1000):
  ix=rng.integers(0,len(Y),len(Y));ds.append(10*(f1_score(Y[ix],a[ix])-f1_score(Y[ix],b[ix])))
 summary.append({'seed':seed,'comparison':'defect_consistency_minus_same7','delta_quality_score':float(10*(f1_score(Y,a)-f1_score(Y,b))),'conditional_bootstrap95':np.quantile(ds,[.025,.975]).tolist(),'changed_rows':int((a!=b).sum())})
# Error strata and oracle budgets on fixed same7 predictions. Oracle corrections are explicitly unavailable at inference.
strata=[]
for seed in cfg['seeds']:
 z=pred['same7'][seed];ntrue=y[:,:-1].sum(1); disagreement=p[:,-1,:].std(1)
 for label,mask in [('true_no_defect',ntrue==0),('true_one_defect',ntrue==1),('true_many_defects',ntrue>=2),('quality_model_high_disagreement',disagreement>=np.quantile(disagreement,.8))]:
  strata.append({'seed':seed,'stratum':label,'n':int(mask.sum()),'quality_prevalence':float(Y[mask].mean()),'error_rate':float((z[mask]!=Y[mask]).mean()),'fp':int(((z==1)&(Y==0)&mask).sum()),'fn':int(((z==0)&(Y==1)&mask).sum())})
 # maximal single-direction budgets
 base=f1_score(Y,z)
 for typ,cand in [('correct_all_false_negatives',(z==0)&(Y==1)),('correct_all_false_positives',(z==1)&(Y==0))]:
  zz=z.copy();zz[cand]=Y[cand];strata.append({'seed':seed,'oracle':typ,'rows':int(cand.sum()),'delta_quality_score':float(10*(f1_score(Y,zz)-base))})
out={'status':'completed','summary':summary,'per_partition':records,'error_strata_and_oracles':strata,'interpretation':{'learned_features':'Only OOF probabilities; no true defect labels are inputs.','oracle':'True defect counts and corrections are diagnostic only and unavailable at inference.','independence_limit':'fit/cal/held are disjoint, but component OOF model-selection histories may have used these labels; results are descriptive cross-calibration.'},'source_sha256':{s['name']:hashlib.sha256(Path(s['path']).read_bytes()).hexdigest() for s in cfg['sources']}}
(D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
