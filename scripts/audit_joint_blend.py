"""Development comparison on fixed OOF; base learners are not nested-refitted."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.metrics import optimize_thresholds, optimize_quality_blend, enforce_quality_consistency, competition_score


def main():
    yframe = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    y = yframe[TARGET_COLUMNS].to_numpy()
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[yframe.index, 'fold'].to_numpy()
    cfg = json.loads(Path('models/ensemble_runB_per_class.json').read_text())
    p = np.stack([pd.read_csv(s, dtype={'item_id': str}).set_index('item_id').loc[yframe.index, ['p_'+c for c in TARGET_COLUMNS]].to_numpy() for s in cfg['sources']], axis=-1)
    grid = np.asarray([(a,b,c,4-a-b-c) for a in range(5) for b in range(5-a) for c in range(5-a-b)], float)/4
    old = np.asarray(cfg['weights'])
    methods = ['reference', 'joint', 'joint_half_equal']
    predictions = {m: np.zeros_like(y) for m in methods}
    records = []
    for held in sorted(set(folds)):
        fit, valid = folds != held, folds == held
        selected = np.zeros((11,4))
        for j in range(11):
            candidates = p[fit,j] @ grid.T
            scores=[]
            for i in range(len(grid)):
                t = optimize_thresholds(y[fit,j:j+1], candidates[:,i:i+1])[0]
                scores.append(f1_score(y[fit,j], candidates[:,i]>=t, zero_division=0))
            selected[j]=grid[np.argmax(scores)]
        for name, w in [('reference', old), ('joint', selected), ('joint_half_equal', .5*selected+.125)]:
            prob = (p*w).sum(-1)
            a,r,t,_ = optimize_quality_blend(y[fit],prob[fit])
            out = enforce_quality_consistency(prob[valid],a,r)>=t
            predictions[name][valid]=out
            records.append({'fold':int(held),'method':name,'weights':w.tolist(),**competition_score(y[valid],out)})
        print('Completed fold',held,flush=True)
    result={'pooled':{m:competition_score(y,v) for m,v in predictions.items()},'folds':records,
            'caveat':'Development OOF comparison only. Candidate weights/thresholds exclude held labels. Reference weights previously used all labels; base checkpoint selection and cross-fold base-training overlap prevent fully nested claims. No test predictions changed.'}
    Path('reports/joint_blend_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['pooled'],indent=2))

if __name__ == '__main__':
    main()
