"""Paired row-bootstrap for the already selected four-seed screening comparison."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency

def read_prediction(directory,seed):
    manifest=json.loads((directory/'manifest.json').read_text())
    ids=manifest['parts']['screen']['ids']
    offset=sum(len(manifest['parts'][p]['ids']) for p in ['train','calibration'])
    with np.load(directory/f'selected_{seed}.npz') as data:
        p=data['probabilities'][offset:]
        pred=enforce_quality_consistency(p,float(data['alpha']),str(data['rule'].item()))>=data['thresholds']
    if len(pred)!=len(ids):raise ValueError('Screen prediction count mismatch')
    return ids,pred

def main():
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    pairs=[];records=[];reference=None
    for seed in [42,43,44,45]:
        baseline='feature_screen_v1' if seed<44 else 'dino_screen_backbone_control_extra_seeds'
        candidate='dinov3_384_screen_v1' if seed<44 else 'dinov3_384_screen_extra_seeds'
        ids,a=read_prediction(Path('reports')/baseline,seed)
        other,b=read_prediction(Path('reports')/candidate,seed)
        if ids!=other or (reference is not None and ids!=reference):raise ValueError('Unaligned IDs')
        reference=ids;y=labels.loc[ids,TARGET_COLUMNS].to_numpy()
        delta=competition_score(y,b)['score']-competition_score(y,a)['score']
        records.append({'seed':seed,'delta':delta});pairs.append((a,b))
    rng=np.random.default_rng(2026);samples=[]
    for _ in range(500):
        idx=rng.integers(0,len(y),len(y))
        samples.append(np.mean([competition_score(y[idx],b[idx])['score']-
            competition_score(y[idx],a[idx])['score'] for a,b in pairs]))
    report={'rows':len(y),'runs':records,'mean_delta':float(np.mean([r['delta'] for r in records])),
        'paired_row_bootstrap_95':np.quantile(samples,[.025,.975]).tolist(),
        'note':'Mean difference across four separately scored models, not a prediction blend. Shared row resampling; fixed fitted models and calibrated thresholds. Does not account for model/feature selection or all training uncertainty. Reused screening data, not independent validation.'}
    Path('reports/dinov3_screen_comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
