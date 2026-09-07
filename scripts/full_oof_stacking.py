import argparse,hashlib,json,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency

def dig(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def historical_reference(p, c):
 # Historical weights are ordered base, runA, geometry, runB; never rely on candidate source position.
 weight_order=c.get('historical_weight_source_order',['base_image','runA_image','base_geometry','runB_image'])
 candidate_order=c.get('source_names',['base_image','runA_image','runB_image','base_geometry','stat_v1_geometry'])
 if set(weight_order) != {'base_image','runA_image','base_geometry','runB_image'}: raise ValueError('historical weight order contract')
 if len(candidate_order) != p.shape[2] or len(set(candidate_order)) != len(candidate_order): raise ValueError('candidate source-name contract')
 source_index={name:i for i,name in enumerate(candidate_order)}
 hist=np.asarray(c['historical_weights'])
 if hist.shape != (11,4) or not np.allclose(hist.sum(1),1): raise ValueError('historical weight shape contract')
 return sum(p[:,:,source_index[name]]*hist[:,j][None,:] for j,name in enumerate(weight_order))

def main():
 a=argparse.ArgumentParser();a.add_argument('--config',required=True);a.add_argument('--output',required=True);z=a.parse_args();c=json.load(open(z.config));out=Path(z.output);out.mkdir(exist_ok=True)
 if (out/'results.json').exists(): raise FileExistsError('fresh results required')
 md=Path(c['model_output']);md.mkdir(parents=True)
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');fo=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id');ids=lab.index
 cols=['p_'+x for x in TARGET_COLUMNS]; arr=[]
 for p in c['sources']:
  d=pd.read_csv(p,dtype={'item_id':str}).set_index('item_id');assert d.index.is_unique and set(d.index)==set(ids) and list(d.columns)==cols;arr.append(d.loc[ids,cols].to_numpy(float))
 p=np.stack(arr,2);assert p.shape==(8964,11,5) and np.isfinite(p).all();y=lab[TARGET_COLUMNS].to_numpy(np.int8);fold=fo.loc[ids,'fold'].to_numpy();
 # all source logits plus label-wise source std/range: cross-label + disagreement.
 q=np.clip(p,1e-5,1-1e-5);x=np.column_stack([np.log(q/(1-q)).reshape(len(ids),-1),q.std(2),q.max(2)-q.min(2)])
 base=historical_reference(p,c)
 saved={'item_id':ids.to_numpy(str),'y':y,'fold':fold};records=[];pool={}
 for outer in sorted(np.unique(fold)):
  tr=np.flatnonzero(fold!=outer);he=np.flatnonzero(fold==outer)
  for seed in (42,43):
   mf,ca=train_test_split(tr,train_size=.7,random_state=seed,stratify=y[tr,-1]);assert not(set(mf)&set(ca) or set(mf)&set(he) or set(ca)&set(he)) and set(mf)|set(ca)==set(tr)
   split=f'o{outer}_s{seed}';saved[split+'_meta_fit']=mf;saved[split+'_cal']=ca;saved[split+'_held']=he
   for kind in ('historical_fixed','logistic','catboost'):
    if kind=='historical_fixed': raw=base[he]
    else:
     raw=np.zeros((len(he),11));mods=[]
     for j in range(11):
      m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=seed)) if kind=='logistic' else CatBoostClassifier(depth=3,iterations=300,learning_rate=.03,l2_leaf_reg=10,random_seed=seed,thread_count=2,verbose=False,allow_writing_files=False)
      m.fit(x[mf],y[mf,j]);raw[:,j]=m.predict_proba(x[he])[:,1];mods.append(m)
      fn=md/f"{split}_{kind}_{j}{'.joblib' if kind=='logistic' else '.cbm'}"
      joblib.dump(m,fn) if kind=='logistic' else m.save_model(fn)
    # calibration raw predictions are recomputed only model fit data -> cal
    if kind=='historical_fixed': calraw=base[ca]
    else:
     calraw=np.column_stack([m.predict_proba(x[ca])[:,1] for m in mods])
    al,ru,th,_=optimize_quality_blend(y[ca],calraw);pr=(enforce_quality_consistency(raw,al,ru)>=th).astype(np.int8);key=f'{kind}_seed{seed}';pool.setdefault(key,np.full_like(y,-1))[he]=pr;saved[f'{split}_{kind}_raw']=raw;saved[f'{split}_{kind}_pred']=pr
    records.append({'outer_fold':int(outer),'seed':seed,'method':kind,'meta_fit_rows':len(mf),'calibration_rows':len(ca),'held_rows':len(he),'alpha':al,'rule':ru,'thresholds':th.tolist(),'metrics':competition_score(y[he],pr),'per_label_f1':{TARGET_COLUMNS[j]:float(f1_score(y[he,j],pr[:,j],zero_division=0)) for j in range(11)}})
   print(split,flush=True)
 np.savez_compressed(out/'raw_held_predictions.npz',**saved);res=[]
 for k,v in pool.items():assert (v>=0).all();res.append({'name':k,'metrics':competition_score(y,v)})
 d={'rows':len(ids),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'source_sha256':{p:dig(p) for p in c['sources']+[c['labels'],c['folds'],c['historical_weight_source']]},'records':records,'pooled':res,'note':'Base OOF/checkpoint selection reused OOF; not nested base learner validation or LB estimate.'};json.dump(d,open(out/'results.json','w'),indent=2)
if __name__=='__main__':main()
