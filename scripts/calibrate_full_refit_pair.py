"""Freeze two full-refit submission recipes using existing aligned fold0 only."""
import json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend,competition_score,enforce_quality_consistency
from scripts.evaluate_image_candidate import calibration_splits,load_predictions


def main():
    out=Path('outputs/full_refit/calibration.json')
    if out.exists():raise FileExistsError(out)
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id')
    ids=labels.index[folds.loc[labels.index,'fold']==0];y=labels.loc[ids,TARGET_COLUMNS].to_numpy()
    paths=['models_siglip2_finetune/oof_image_fold_0.csv','models_dinov2_finetune/oof_image_fold_0.csv']
    p=[load_predictions(path,ids) for path in paths]
    grid=[.25,.5,.75];splits=calibration_splits(y,None)
    nested=np.zeros_like(y,dtype=bool);weights=[]
    for fit,valid in splits:
        candidates=[]
        for w in grid:
            probs=w*p[0]+(1-w)*p[1];a,r,t,m=optimize_quality_blend(y[fit],probs[fit])
            candidates.append((m['score'],w,a,r,t))
        _,w,a,r,t=max(candidates,key=lambda z:z[0]);weights.append(w)
        nested[valid]=enforce_quality_consistency((w*p[0]+(1-w)*p[1])[valid],a,r)>=t
    recipes={}
    a,r,t,m=optimize_quality_blend(y,p[0]);recipes['single']={'siglip_weight':1.,'alpha':a,'rule':r,'thresholds':t.tolist(),'same_fold_tuned':m}
    candidates=[]
    for w in grid:
        a,r,t,m=optimize_quality_blend(y,w*p[0]+(1-w)*p[1]);candidates.append((m['score'],w,a,r,t,m))
    _,w,a,r,t,m=max(candidates,key=lambda z:z[0])
    recipes['blend']={'siglip_weight':w,'alpha':a,'rule':r,'thresholds':t.tolist(),'same_fold_tuned':m}
    report={'recipes':recipes,'fold':0,'rows':len(ids),'nested_blend_score':competition_score(y,nested),
        'nested_weights':weights,'weight_grid':grid,'sources':{path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths},
        'note':'Weights and thresholds use fold0 labels only, no test labels. Nested calibration includes weight selection; backbone/checkpoint selection already used this development fold. Not independent holdout or guaranteed LB gain.'}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
