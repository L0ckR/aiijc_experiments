"""Matched one-epoch fold1 near-good evaluation; no training or HPO."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend,optimize_thresholds
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,ids,exact=False):
 d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id');cols=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or (set(d.index)!=set(ids) if exact else not set(ids).issubset(set(d.index))) or list(d.columns)!=cols:raise ValueError('ID/target contract '+p)
 a=d.loc[ids,cols].to_numpy(float)
 if not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('probability contract '+p)
 return a
def blend(sig,dino,stat):
 return .45*sig+.45*dino+.10*stat
def quality_recipe(sig,dino):
 return .5*sig+.5*dino
def coupled_quality_recipe(sig,dino,stat):
 p=blend(sig,dino,stat);p[:,-1]=.5*sig[:,-1]+.5*dino[:,-1];return p
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cp=Path(a.config);c=json.loads(cp.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh output required')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
 control_frame=pd.read_csv(c['matched_control'],dtype={'item_id':str});ids=pd.Index(control_frame.item_id.astype(str))
 if len(ids)!=2965 or not ids.is_unique or not (folds.loc[ids,'fold']==1).all():raise ValueError('exact fold1 control IDs')
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);control=load(c['matched_control'],ids,True);candidate=load(c['near_good'],ids,True);historical=load(c['historical_siglip'],ids);dino=load(c['dino'],ids);stat=load(c['stat'],ids)
 defect_raw={'control_standalone':control,'candidate_standalone':candidate,'historical_standalone':historical}
 quality_raw=dict(defect_raw)
 for prefix,sig in [('control',control),('candidate',candidate),('historical',historical)]:
  for recipe in ('blend_coupled','blend_production'):
   name=prefix+'_'+recipe;defect_raw[name]=blend(sig,dino,stat);quality_raw[name]=coupled_quality_recipe(sig,dino,stat) if recipe=='blend_coupled' else quality_recipe(sig,dino)
 binary={k:np.zeros_like(y) for k in defect_raw};parts=[];coverage=np.zeros(len(ids),np.int8)
 for outer,(cal,held) in enumerate(calibration_splits(y)):
  coverage[held]+=1;row={'outer':outer,'calibration_ids':ids[cal].tolist(),'held_ids':ids[held].tolist(),'methods':{}}
  for name,p in defect_raw.items():
   q=quality_raw[name];alpha,rule,qthr,_=optimize_quality_blend(y[cal],q[cal]);dt=optimize_thresholds(y[cal,:10],p[cal,:10]);b=np.zeros((len(held),11),np.int8);b[:,:10]=p[held,:10]>=dt;b[:,10]=enforce_quality_consistency(q[held],alpha,rule)[:,10]>=qthr[10];binary[name][held]=b
   row['methods'][name]={'quality_alpha':alpha,'quality_rule':rule,'quality_threshold':float(qthr[10]),'quality_recipe_thresholds_all11_diagnostic':qthr.tolist(),'defect_thresholds':dt.tolist(),'metrics':competition_score(y[held],b)}
  parts.append(row)
 if not np.all(coverage==1):raise ValueError('held coverage')
 support=y[:,:10].sum(0);weights=np.r_[10*support/support.sum(),10];summ=[]
 for name,p in defect_raw.items():
  pre,re,f1,sup=precision_recall_fscore_support(y,binary[name],average=None,zero_division=0);summ.append({'name':name,'role':'causal_candidate' if name.startswith('candidate') else 'matched_control' if name.startswith('control') else 'descriptive_historical_different_selected_epoch','metrics':competition_score(y,binary[name]),'per_label':{n:{'AP':float(average_precision_score(y[:,j],quality_raw[name][:,j] if j==10 else p[:,j])),'f1':float(f1[j]),'precision':float(pre[j]),'recall':float(re[j]),'support':int(sup[j]),'score_contribution':float(weights[j]*f1[j])} for j,n in enumerate(TARGET_COLUMNS)}})
 lookup={x['name']:x for x in summ};comparisons=[];rng=np.random.default_rng(20260907)
 for scope in ('standalone','blend_coupled','blend_production'):
  ca='candidate_'+scope;co='control_'+scope;d=lookup[ca]['metrics']['score']-lookup[co]['metrics']['score'];boots=[]
  for _ in range(500):
   ix=rng.integers(0,len(y),len(y));boots.append(competition_score(y[ix],binary[ca][ix])['score']-competition_score(y[ix],binary[co][ix])['score'])
  comparisons.append({'scope':scope,'candidate_minus_matched_control':d,'quality_contribution_delta':lookup[ca]['per_label']['OUTPUT:quality']['score_contribution']-lookup[co]['per_label']['OUTPUT:quality']['score_contribution'],'defect_contribution_delta':sum(lookup[ca]['per_label'][n]['score_contribution']-lookup[co]['per_label'][n]['score_contribution'] for n in TARGET_COLUMNS[:10]),'conditional_bootstrap500_95':np.quantile(boots,[.025,.975]).tolist()})
 paths=[c[k] for k in ('matched_control','near_good','historical_siglip','dino','stat','labels','folds')]+[a.config,__file__,'src/metrics.py','scripts/evaluate_image_candidate.py'];hashes={p:sha(p) for p in paths}
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'probabilities.npz',item_id=ids.to_numpy(str),y=y,**{name+'_defect_raw':v for name,v in defect_raw.items()},**{name+'_quality_recipe_raw':v for name,v in quality_raw.items()});np.savez_compressed(out/'binaries.npz',item_id=ids.to_numpy(str),y=y,**binary);(out/'split_ids.json').write_text(json.dumps(parts)+'\n')
 result={'status':'completed','rows':len(ids),'fold':1,'summaries':summ,'causal_comparisons':comparisons,'source_sha256':hashes,'protocol':'Fresh matched one-epoch control vs near-good one-epoch candidate. Both standalone and fixed blend independently use calibration_splits(y), seed2026. Defect thresholds fit on .45/.45/.10 defect raw. Two blend quality recipes are both reported: historical coupled reconciliation uses those defect channels with .5/.5 direct quality; production-separate reconciliation uses .5Sig+.5DINO for all11 quality-recipe channels. Historical queue SigLIP is descriptive only because selected epoch differs.','limitations':['Conditional bootstrap fixes saved predictions/calibration and reused development rows.','DINO/stat are the same OOF rows in both blend arms; only SigLIP differs.','No test export or model selection.']};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(comparisons,indent=2))
if __name__=='__main__':main()
