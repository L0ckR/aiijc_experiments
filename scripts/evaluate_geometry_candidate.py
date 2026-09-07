"""Compare replacing geometry probabilities in the fixed current image ensemble."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',required=True)
    args=parser.parse_args(); directory=Path(args.models)
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold'].to_numpy()
    candidate_folds=pd.read_csv(directory/'folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold'].to_numpy()
    if not np.array_equal(folds,candidate_folds): raise ValueError('Different fold assignments')
    y=labels[TARGET_COLUMNS].to_numpy(); columns=[f'p_{c}' for c in TARGET_COLUMNS]
    arrays=[]
    for path in ['models/oof_image.csv','models_runA/oof_image.csv','models/oof_geometry.csv','models_runB/oof_image.csv',str(directory/'oof_geometry.csv')]:
        f=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
        if not f.index.is_unique or set(f.index)!=set(labels.index): raise ValueError(f'OOF coverage mismatch: {path}')
        arrays.append(f.loc[labels.index,columns].to_numpy())
    old=json.loads(Path('models/ensemble_runB_per_class.json').read_text()); weights=np.asarray(old['weights'])
    results=[]
    for share in [0,.5,1]:
        probability=sum(arrays[i]*weights[:,i] for i in [0,1,3])
        probability+=(arrays[2]*(1-share)+arrays[4]*share)*weights[:,2]
        alpha,rule,threshold,metrics=optimize_quality_blend(y,probability)
        prediction=np.zeros_like(y)
        for fold in sorted(set(folds)):
            train,valid=folds!=fold,folds==fold
            a,r,t,_=optimize_quality_blend(y[train],probability[train])
            prediction[valid]=enforce_quality_consistency(probability[valid],a,r)>=t
        result={'geometry_replacement_share':share,'oof_metrics':metrics,
                'heldout_calibration_metrics':competition_score(y,prediction),
                'quality_alpha':alpha,'quality_rule':rule,'thresholds':dict(zip(TARGET_COLUMNS,threshold.tolist()))}
        results.append(result)
        print(share,metrics, result['heldout_calibration_metrics'],flush=True)
    report={'candidate':str(directory),'note':'Image weights previously selected on full OOF. Held-out calibration is not nested model validation.', 'results':results}
    (directory/'ensemble_comparison.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()
