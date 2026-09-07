"""All-target stacking of current cached models with disjoint meta/cal/held rows."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend, enforce_quality_consistency, competition_score

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def calibrate(y, p, held):
    a,r,t,_=optimize_quality_blend(y,p)
    return (enforce_quality_consistency(held,a,r)>=t).astype(np.int8),dict(alpha=a,rule=r,thresholds=t.tolist())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);models=Path(cfg['models'])
    assert not (out/'results.json').exists();models.mkdir(parents=True,exist_ok=False)
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv(cfg['folds'],dtype={'item_id':str}).set_index('item_id')
    assert labels.index.is_unique and folds.index.is_unique and set(labels.index)==set(folds.index)
    ids=labels.index;assert len(ids)==8964
    assert cfg['source_names']==['siglip','dino','stat']
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);p=[]
    for path in cfg['sources']:
        df=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
        assert df.index.is_unique and set(ids)==set(df.index)
        a=df.loc[ids,['p_'+c for c in TARGET_COLUMNS]].to_numpy(float)
        assert np.isfinite(a).all() and ((a>=0)&(a<=1)).all();p.append(a)
    p=np.stack(p,axis=2);logits=np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)))
    x=np.column_stack([logits.reshape(len(ids),-1),p.mean(2),p.std(2),p.min(2),p.max(2)])
    old=.5*p[:,:,0]+.5*p[:,:,1];defect=.45*p[:,:,0]+.45*p[:,:,1]+.1*p[:,:,2]
    outputs={};records=[];splitids={};coverage={seed:np.zeros(len(ids),int) for seed in cfg['seeds']};raw={'item_id':ids.to_numpy(str),'y':y};started=time.monotonic()
    for outer,(train,held) in enumerate(calibration_splits(y)):
        for seed in cfg['seeds']:
            coverage[seed][held]+=1
            fit,cal=train_test_split(train,train_size=.7,random_state=seed,stratify=y[train,-1])
            assert not(set(fit)&set(cal) or set(fit)&set(held) or set(cal)&set(held))
            for name,ix in [('fit',fit),('cal',cal),('held',held)]:splitids[f'o{outer}_s{seed}_{name}']=ix
            pred,dc=calibrate(y[cal],defect[cal],defect[held]);q,qc=calibrate(y[cal],old[cal],old[held]);pred[:,-1]=q[:,-1]
            outputs.setdefault(f'baseline_s{seed}',np.zeros_like(y))[held]=pred
            records.append({'method':'baseline','outer':outer,'seed':seed,'defect_calibration':dc,'quality_calibration':qc,'metrics':competition_score(y[held],pred)})
            for method in cfg['methods']:
                pc=np.zeros((len(cal),11));ph=np.zeros((len(held),11))
                for j in range(11):
                    xx=logits[:,j,:] if method=='logistic_same_label' else x
                    assert len(np.unique(y[fit,j]))==2
                    if method.startswith('logistic'):
                        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500,random_state=seed))
                    else:m=CatBoostClassifier(depth=3,iterations=250,learning_rate=.03,l2_leaf_reg=10,thread_count=2,random_seed=seed,verbose=False,allow_writing_files=False)
                    m.fit(xx[fit],y[fit,j]);pc[:,j]=m.predict_proba(xx[cal])[:,1];ph[:,j]=m.predict_proba(xx[held])[:,1]
                    file=models/f'{method}_o{outer}_s{seed}_target{j}'
                    if method.startswith('logistic'):joblib.dump(m,str(file)+'.joblib')
                    else:m.save_model(str(file)+'.cbm')
                binary,recipe=calibrate(y[cal],pc,ph);key=f'{method}_s{seed}'
                outputs.setdefault(key,np.zeros_like(y))[held]=binary
                raw[f'{key}_o{outer}_cal']=pc;raw[f'{key}_o{outer}_held']=ph
                records.append({'method':method,'outer':outer,'seed':seed,'calibration':recipe,'metrics':competition_score(y[held],binary)})
                print(f'outer={outer} seed={seed} method={method} score={records[-1]["metrics"]["score"]:.6f}',flush=True)
    assert all((count==1).all() for count in coverage.values())
    np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),y=y,**outputs)
    np.savez_compressed(out/'raw_probabilities.npz',**raw);np.savez_compressed(out/'splits.npz',**splitids)
    result=[]
    for name,pred in outputs.items():
        seed=int(name.rsplit('_s',1)[1]);b=outputs[f'baseline_s{seed}'];m=competition_score(y,pred)
        precision,recall,f1,support=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
        result.append({'name':name,'metrics':m,'delta':m['score']-competition_score(y,b)['score'],
          'per_label':{k:{'f1':float(f1[j]),'precision':float(precision[j]),'recall':float(recall[j]),'support':int(support[j])} for j,k in enumerate(TARGET_COLUMNS)}})
    comparisons=[]
    for row in result:
        name=row['name'];seed=int(name.rsplit('_s',1)[1])
        if name.startswith('baseline'): continue
        rng=np.random.default_rng(20260907);deltas=[]
        for _ in range(500):
            ix=rng.integers(0,len(y),len(y))
            deltas.append(competition_score(y[ix],outputs[name][ix])['score']-competition_score(y[ix],outputs[f'baseline_s{seed}'][ix])['score'])
        comparisons.append({'name':name,'delta':row['delta'],'conditional_bootstrap95':np.quantile(deltas,[.025,.975]).tolist()})
    (out/'results.json').write_text(json.dumps({'rows':8964,'pooled':result,'comparisons':comparisons,'per_partition':records,'seconds':time.monotonic()-started,
      'source_sha256':{s:digest(s) for s in cfg['sources']+[cfg['labels'],cfg['folds']]},'config_sha256':digest(args.config),'script_sha256':digest(__file__),
      'note':'All 11 outputs trained, not fixed-weight blending. Meta/cal/held disjoint. Base checkpoint and feature selection reused development; no independent LB guarantee.'},indent=2)+'\n')

if __name__=='__main__':main()
