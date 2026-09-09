#!/usr/bin/env python3
"""Frozen nested-r02 quality-only geometry heads; defects remain exact stack7 baseline."""
import argparse,hashlib,json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import SOURCES,load_predictions,ids_sha256
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.metrics import competition_score

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def logit(x):
 x=np.clip(x,1e-5,1-1e-5);return np.log(x/(1-x))
def pred_meta(models,p):
 return np.column_stack([m.predict_proba(logit(p[:,j,:]))[:,1] if not isinstance(m,float) else np.full(len(p),m) for j,m in enumerate(models)])
def features(geo, ids, cols): return geo.loc[ids,cols].replace([np.inf,-np.inf],np.nan).to_numpy('f4')
def fit_predict(kind,x,y,fit,cal,held,seed):
 if kind=='logistic_raw87':
  m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,solver='lbfgs',random_state=seed)); med=np.nanmedian(x[fit],0);med[~np.isfinite(med)]=0;x=np.where(np.isfinite(x),x,med);m.fit(x[fit],y[fit]);return m.predict_proba(x[cal])[:,1],m.predict_proba(x[held])[:,1]
 depth=3 if kind=='catboost_raw87_d3' else 4
 m=CatBoostClassifier(iterations=300,depth=depth,learning_rate=.05,l2_leaf_reg=10,loss_function='Logloss',auto_class_weights='SqrtBalanced',random_seed=seed,thread_count=4,verbose=False,allow_writing_files=False);m.fit(x[fit],y[fit]);return m.predict_proba(x[cal])[:,1],m.predict_proba(x[held])[:,1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 if out.exists():raise FileExistsError(out)
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pinned input '+p)
 plan=json.loads(Path(c['splits']).read_text()); ids=np.asarray(plan['item_ids'],str); pos={v:i for i,v in enumerate(ids)}; labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy('i1')
 raw=pd.read_csv(c['geometry'],dtype={'item_id':str}).set_index('item_id').loc[ids]; raw87=c['raw87_columns']; clean=pd.read_csv(c['cleaned_geometry'],dtype={'item_id':str}).set_index('item_id').loc[ids,c['cleaned_columns']]
 jobs={};
 for entry in json.loads(Path(c['jobs']).read_text()):
  j=json.loads(Path(entry['path']).read_text());jobs[(j['outer'],j['role'],j['inner'],j['source'])]=j
 bins={k:np.zeros((len(ids),11),'u1') for k in ('baseline',*c['arms'])}; probs={k:np.zeros(len(ids),'f4') for k in bins};records=[]
 for outer in plan['outer_splits']:
  o=outer['outer'];dev,cal,held=[outer[x] for x in ('dev_ids','cal_ids','held_ids')]; devix=np.array([pos[x] for x in dev]);calix=np.array([pos[x] for x in cal]);heldix=np.array([pos[x] for x in held]);di={x:i for i,x in enumerate(dev)}
  oof=np.full((len(dev),11,7),np.nan); cp=np.empty((len(cal),11,7));hp=np.empty((len(held),11,7))
  for si,s in enumerate(SOURCES):
   for inner in outer['inner_splits']:
    j=jobs[o,'inner',inner['inner'],s]; v=load_predictions(Path(j['output_dir'])/'predictions.npz',inner['val_ids']);oof[[di[x] for x in inner['val_ids']],:,si]=v
   j=jobs[o,'dev',None,s];v=load_predictions(Path(j['output_dir'])/'predictions.npz',cal+held);cp[:,:,si]=v[:len(cal)];hp[:,:,si]=v[len(cal):]
  meta=joblib.load(Path(c['model_root'])/'meta'/f'outer{o}_stack7.joblib')['models'];qc=pred_meta(meta,cp);qh=pred_meta(meta,hp);dc=qc[:,:10];dh=qh[:,:10];recipe=fit_block_calibration_v2(labels[calix],qc,dc);base=apply_block_calibration_v2(qh,dh,recipe);bins['baseline'][heldix]=base;probs['baseline'][heldix]=qh[:,10]
  for arm in c['arms']:
   g=raw if arm!='catboost_cleaned808_d4' else clean; cols=raw87 if g is raw else c['cleaned_columns'];x=np.c_[logit(np.concatenate([oof[:,10,:],cp[:,10,:],hp[:,10,:]])),features(g,dev+cal+held,cols)]
   d=len(dev);e=d+len(cal);sc,sh=fit_predict(arm,x,labels[np.r_[devix,calix,heldix],10],np.arange(d),np.arange(d,e),np.arange(e,len(x)),42+o);t=float(optimize_f1_thresholds(labels[calix,[10]],sc[:,None])[0]);b=base.copy();b[:,10]=(sh>=t);bins[arm][heldix]=b;probs[arm][heldix]=sh;records.append({'outer':o,'arm':arm,'threshold':t,'metrics':competition_score(labels[heldix],b),'cal_ids_sha256':ids_sha256(cal),'dev_ids_sha256':ids_sha256(dev),'held_ids_sha256':ids_sha256(held)})
 out.mkdir(parents=True);np.savez_compressed(out/'predictions.npz',item_id=ids,labels=labels,**{k+'_binary':v for k,v in bins.items()},**{k+'_quality_probability':v for k,v in probs.items()});base_score=competition_score(labels,bins['baseline'])['score'];res={'status':'completed','pooled':{k:{'metrics':competition_score(labels,v),'delta_vs_baseline':competition_score(labels,v)['score']-base_score} for k,v in bins.items()},'per_outer':records,'protocol':'Quality-only heads fit dev inner-OOF seven-source logits plus geometry; thresholds fit cal only; defects copy exact stack7 baseline binaries.','limitations':['Nested r02 development data are reused; no external validation.','Geometry associations are descriptive, not feature selection.'],'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(a.config)}}; (out/'results.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
