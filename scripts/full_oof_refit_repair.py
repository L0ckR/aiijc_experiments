"""Nested outer-fold repair for full OOF SigLIP/DINO/stat stacking; CPU only."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, optimize_thresholds, optimize_quality_blend, enforce_quality_consistency

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def logit(p):
 p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
def save(p,x): Path(p).write_text(json.dumps(x,indent=2)+'\n')
def load(path,ids):
 d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id'); c=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or not set(ids).issubset(d.index) or not set(c).issubset(d):raise ValueError(f'ID/column mismatch {path}')
 x=d.loc[ids,c].to_numpy(float)
 if not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise ValueError(f'probability range {path}')
 return x
def model(kind,seed,cfg):
 if kind=='same_label_lr':return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500,random_state=seed))
 if kind=='cross_label_extra_trees':return ExtraTreesClassifier(n_estimators=128,max_depth=5,min_samples_leaf=20,max_features=.7,class_weight='balanced',random_state=seed,n_jobs=cfg['threads'])
 raise ValueError(kind)
def features(x,target,kind): return np.stack([logit(x[:,s,target]) for s in range(3)],1) if kind=='same_label_lr' else logit(x).transpose(0,2,1).reshape(len(x),-1)
def fit_predict(kind,seed,cfg,x,y,train,predict):
 out=np.empty((len(predict),11)); info=[]
 for j in range(11):
  m=model(kind,seed,cfg);m.fit(features(x,j,kind)[train],y[train,j]);out[:,j]=m.predict_proba(features(x,j,kind)[predict])[:,1]
  final=m[-1] if kind=='same_label_lr' else m; scaler=m[0] if kind=='same_label_lr' else None
  info.append({'target':TARGET_COLUMNS[j],'classes':final.classes_.tolist(),'coef':getattr(final,'coef_',None).tolist() if hasattr(final,'coef_') else None,'intercept':getattr(final,'intercept_',None).tolist() if hasattr(final,'intercept_') else None,'scaler_mean':scaler.mean_.tolist() if scaler is not None else None,'scaler_scale':scaler.scale_.tolist() if scaler is not None else None,'feature_importances':getattr(final,'feature_importances_',None).tolist() if hasattr(final,'feature_importances_') else None})
 return out,info
def details(y,raw,binary,base):
 support=y[:,:10].sum(0);total=support.sum();r={}
 for j,n in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],binary[:,j],zero_division=0));bf=float(f1_score(y[:,j],base[:,j],zero_division=0))
  r[n]={'support':int(support[j]) if j<10 else int(y[:,j].sum()),'f1':f,'baseline_f1':bf,'AP':float(average_precision_score(y[:,j],raw[:,j])),'contribution_delta':float(10*support[j]/total*(f-bf)) if j<10 else float(10*(f-bf))}
 return r
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 if (out/'results.json').exists():raise FileExistsError('fresh report required')
 labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
 if not labels.index.is_unique or not folds.index.is_unique or set(labels.index)!=set(folds.index):raise ValueError('label/fold contract')
 ids=labels.index;y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);fold=folds.loc[ids,'fold'].to_numpy()
 if len(ids)!=8964 or not np.array_equal(np.unique(fold),[0,1,2]):raise ValueError('expected original 3 folds')
 paths=[*c['sources'],c['labels'],c['folds'],a.config,__file__,'src/metrics.py'];hashes={str(p):sha(p) for p in paths}
 source=np.stack([load(p,ids) for p in c['sources']],1);base=np.einsum('s,nst->nt',np.asarray(c['fixed_defect_weights']),source);base[:,10]=.5*source[:,0,10]+.5*source[:,1,10]
 raw={'item_id':ids.to_numpy(str),'fixed_blend':base};bins={'item_id':ids.to_numpy(str)};split_rows=[];records=[];model_info={}
 fixed_full=np.zeros_like(y);fixed_q=np.zeros_like(y);candidate_store={}
 for outer in range(3):
  held=np.flatnonzero(fold==outer);fit=np.flatnonzero(fold!=outer);inner=np.unique(fold[fit])
  # Fixed production semantics: raw quality .5SigLIP+.5DINO and raw defects .45/.45/.10, separately thresholded on outer-fit.
  thr=optimize_thresholds(y[fit],base[fit]);fixed_full[held]=base[held]>=thr
  fixed_q[held]=fixed_full[held]
  inner_oof={}
  for kind in c['methods']:
   for seed in c['seeds_for_method'].get(kind,[42]):
    key=f'{kind}_seed{seed}';inner_p=np.zeros((len(fit),11));fit_pos={v:i for i,v in enumerate(fit)}; inner_rows=[]
    for inn in inner:
     iv=fit[fold[fit]==inn];it=fit[fold[fit]!=inn];p,_=fit_predict(kind,seed,c,source,y,it,iv);inner_p[[fit_pos[v] for v in iv]]=p
     inner_rows.append({'meta_train_ids':ids[it].tolist(),'calibration_ids':ids[iv].tolist()})
    final_p,info=fit_predict(kind,seed,c,source,y,fit,held);candidate_store[(kind,seed,outer)]=(final_p,inner_p,info,inner_rows)
  split_rows.append({'outer_fold':outer,'outer_eval_ids':ids[held].tolist(),'outer_fit_ids':ids[fit].tolist(),'fixed_calibration_ids':ids[fit].tolist()})
  raw['fixed_blend'][held]=base[held]
 # finalize candidate raw/binaries with all outer predictions and calibration from each outer fit's inner OOF.
 bins['fixed_full']=fixed_full;bins['fixed_defect_only']=fixed_full
 for kind in c['methods']:
  for seed in c['seeds_for_method'].get(kind,[42]):
   key=f'{kind}_seed{seed}';pall=np.zeros_like(base);bfull=np.zeros_like(y);bdef=np.zeros_like(y);model_info[key]=[]
   for outer in range(3):
    held=np.flatnonzero(fold==outer);fit=np.flatnonzero(fold!=outer);p,inner_p,info,inner_rows=candidate_store[(kind,seed,outer)];pall[held]=p
    thr=optimize_thresholds(y[fit],inner_p);bfull[held]=p>=thr
    dt=optimize_thresholds(y[fit,:10],inner_p[:,:10]);bdef[held,:10]=p[:,:10]>=dt;bdef[held,10]=fixed_q[held,10]
    model_info[key].append({'outer_fold':outer,'models':info,'inner_crossfit':inner_rows,'full_thresholds':thr.tolist(),'defect_thresholds':dt.tolist()})
   raw[key]=pall;bins[key+'_full']=bfull;bins[key+'_defect_only']=bdef
   for arm,b in [('full',bfull),('defect_only',bdef)]:
    pooled=competition_score(y,b);byfold=[]
    for outer in range(3):
     ix=fold==outer;byfold.append({'outer_fold':outer,'metrics':competition_score(y[ix],b[ix]),'per_label':details(y[ix],pall[ix],b[ix],fixed_full[ix])})
    records.append({'method':kind,'seed':seed,'arm':arm,'pooled_metrics':pooled,'delta_vs_fixed':pooled['score']-competition_score(y,fixed_full)['score'],'per_label':details(y,pall,b,fixed_full),'outer_folds':byfold,'quality_exact_fixed_control':bool(np.array_equal(b[:,10],fixed_full[:,10])) if arm=='defect_only' else False})
 if hashes!={str(p):sha(p) for p in paths}:raise ValueError('source changed during run')
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'raw_probabilities.npz',**raw);np.savez_compressed(out/'crossfit_binaries.npz',**bins);save(out/'split_ids.json',split_rows);save(out/'model_parameters.json',model_info)
 stat=np.load(c['historical_stat10_reference'],allow_pickle=False);fold0=np.flatnonzero(fold==0);sp=pd.Index(stat['item_id'].astype(str)).get_indexer(ids[fold0]);hist=np.asarray(stat['prediction'][sp],np.int8)
 if (sp<0).any() or hist.shape!=(len(fold0),11):raise ValueError('historical stat10 alignment')
 fixed={'full':competition_score(y,fixed_full),'defect_only':competition_score(y,fixed_full),'outer_folds':[{'outer_fold':f,'metrics':competition_score(y[fold==f],fixed_full[fold==f])} for f in range(3)]}
 save(out/'results.json',{'run_id':c['run_id'],'status':'completed','protocol':'Original outer folds; meta final fit uses two folds, calibration probabilities use leave-one-inner-fold training. Fixed quality is separate .5 SigLIP+.5 DINO; fixed defects .45 SigLIP+.45 DINO+.10 stat. No test inference/export.','fixed_baseline':fixed,'historical_stat10_fold0_secondary':{'metrics':competition_score(y[fold0],hist),'note':'Descriptive historical fold0 reference only: its 3003-row crossfit calibration differs from this run outer-fit5961 protocol and is not a matched production-control delta.'},'records':records,'source_sha256':hashes,'artifact_keys':{'raw_probabilities':list(raw),'binaries':list(bins)},'artifacts':{'raw_probabilities':str(out/'raw_probabilities.npz'),'binaries':str(out/'crossfit_binaries.npz'),'split_ids':str(out/'split_ids.json'),'model_parameters':str(out/'model_parameters.json')},'limitations':'Base OOF predictions are development artifacts: the base producers and their checkpoint selection may have seen labels in rows serving as outer held evaluation for this meta study. Outer folds protect meta fitting/calibration only; results are not fully nested independent validation.'})
if __name__=='__main__':main()
