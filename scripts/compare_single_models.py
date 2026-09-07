"""Aligned individual-model evaluation, never blend their predictions."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from scripts.evaluate_image_candidate import calibration_splits,load_predictions


def evaluate(y,p,splits):
    pred=np.zeros_like(y,dtype=bool)
    for fit,valid in splits:
        a,r,t,_=optimize_quality_blend(y[fit],p[fit])
        pred[valid]=enforce_quality_consistency(p[valid],a,r)>=t
    return {'cross_calibrated':competition_score(y,pred),
            'same_rows_tuned':optimize_quality_blend(y,p)[-1],
            'per_label_f1':dict(zip(TARGET_COLUMNS,f1_score(y,pred,average=None,zero_division=0).tolist()))},pred


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--baseline',required=True)
    ap.add_argument('--candidate',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--fold',type=int,default=0);args=ap.parse_args()
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold']
    ids=labels.index[folds==args.fold] if args.fold>=0 else labels.index
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy()
    splits=calibration_splits(y,folds.loc[ids].to_numpy() if args.fold<0 else None)
    results={};predictions=[]
    for name,path in [('baseline',args.baseline),('candidate',args.candidate)]:
        actual=pd.read_csv(path,usecols=['item_id'],dtype=str).item_id
        if set(actual)!=set(ids):raise ValueError(f'Expected exact validation coverage: {path}')
        result,pred=evaluate(y,load_predictions(path,ids),splits)
        results[name]=result;predictions.append(pred)
    rng=np.random.default_rng(2026);deltas=[]
    for _ in range(200):
        idx=rng.integers(0,len(y),len(y))
        deltas.append(competition_score(y[idx],predictions[1][idx])['score']-
                      competition_score(y[idx],predictions[0][idx])['score'])
    report={'rows':len(y),'fold':args.fold,'paths':{'baseline':args.baseline,'candidate':args.candidate},
        'results':results,'delta':results['candidate']['cross_calibrated']['score']-results['baseline']['cross_calibrated']['score'],
        'paired_bootstrap_95':np.quantile(deltas,[.025,.975]).tolist(),
        'note':'Individual models, no blending. Same original validation IDs. Within-fold calibration for fold>=0; original-fold calibration for full OOF. Checkpoint/feature selection already used validation labels: not nested or independent validation.'}
    destination=Path(args.out);destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
