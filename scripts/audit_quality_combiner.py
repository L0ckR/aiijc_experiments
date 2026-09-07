"""Quality-only stacking diagnostic with disjoint meta fit/calibration rows."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend, enforce_quality_consistency, optimize_thresholds, competition_score


def main():
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    y=labels[TARGET_COLUMNS].to_numpy()
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold'].to_numpy()
    cfg=json.loads(Path('models/ensemble_runB_per_class.json').read_text())
    p=np.stack([pd.read_csv(s,dtype={'item_id':str}).set_index('item_id').loc[labels.index,['p_'+c for c in TARGET_COLUMNS]].to_numpy() for s in cfg['sources']],axis=-1)
    blend=(p*np.asarray(cfg['weights'])).sum(-1)
    defects=np.sort(blend[:,:10],axis=1)
    x=np.column_stack([p[:,-1], defects[:,-3:], defects.sum(1),p[:,:10].std(2).mean(1), np.prod(1-defects,axis=1)])
    assert np.isfinite(x).all()
    predictions={k:np.zeros_like(y) for k in ['reference','quality_C001','quality_C01']}
    records=[]
    for held in sorted(set(folds)):
        fit=np.flatnonzero(folds!=held); valid=np.flatnonzero(folds==held)
        train,cal=train_test_split(fit,test_size=.3,random_state=42,stratify=y[fit,-1])
        assert not(set(train)&set(cal) or set(fit)&set(valid))
        a,r,t,_=optimize_quality_blend(y[cal],blend[cal])
        base=enforce_quality_consistency(blend[valid],a,r)>=t
        predictions['reference'][valid]=base
        for name,c in [('quality_C001',.01),('quality_C01',.1)]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=42))
            model.fit(x[train],y[train,-1])
            threshold=optimize_thresholds(y[cal,-1:],model.predict_proba(x[cal])[:,1:])[0]
            pred=base.copy();pred[:,-1]=model.predict_proba(x[valid])[:,1]>=threshold
            predictions[name][valid]=pred
        records.append({'fold':int(held),'fit':len(train),'calibration':len(cal),'validation':len(valid),'scores':{k:competition_score(y[valid],v[valid]) for k,v in predictions.items()}})
    out={'pooled':{k:competition_score(y,v) for k,v in predictions.items()},'folds':records,'caveat':'Meta fit/calibration/validation disjoint. Fixed base OOF is NOT nested-refitted; original ensemble weights and checkpoints were selected using OOF labels. Development evidence only; no LB prediction.'}
    Path('reports/quality_combiner_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
