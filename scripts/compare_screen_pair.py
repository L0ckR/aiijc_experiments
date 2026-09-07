"""Paired, fixed-threshold screen comparison; bootstrap is conditional on fitted models."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency


def aligned_parts(candidate,control):
    a=json.loads((Path(candidate)/'manifest.json').read_text())['parts']
    b=json.loads((Path(control)/'manifest.json').read_text())['parts']
    for part in ['train','calibration','screen']:
        if a[part]['ids']!=b[part]['ids']:raise ValueError('Mismatched split/order')
    ids=sum([a[part]['ids'] for part in ['train','calibration','screen']],[])
    if len(ids)!=len(set(ids)):raise ValueError('Overlapping split IDs')
    return a


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--candidate',required=True);ap.add_argument('--control',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[42,43])
    args=ap.parse_args();parts=aligned_parts(args.candidate,args.control)
    y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[parts['screen']['ids'],TARGET_COLUMNS].to_numpy()
    total=sum(len(parts[p]['ids']) for p in parts);predictions=[]
    for root in [args.candidate,args.control]:
        runs=[]
        for seed in args.seeds:
            with np.load(Path(root)/f'selected_{seed}.npz',allow_pickle=False) as data:
                p=data['probabilities']
                if p.shape!=(total,len(TARGET_COLUMNS)) or not np.isfinite(p).all():raise ValueError('Invalid probabilities')
                runs.append(enforce_quality_consistency(p[-len(y):],float(data['alpha']),str(data['rule']))>=data['thresholds'])
        predictions.append(runs)
    deltas=[competition_score(y,a)['score']-competition_score(y,b)['score'] for a,b in zip(*predictions)]
    rng=np.random.default_rng(2026);boot=[]
    for _ in range(300):
        ix=rng.integers(0,len(y),len(y))
        boot.append(np.mean([competition_score(y[ix],a[ix])['score']-competition_score(y[ix],b[ix])['score'] for a,b in zip(*predictions)]))
    per_label={label:float(np.mean([f1_score(y[:,j],a[:,j],zero_division=0)-f1_score(y[:,j],b[:,j],zero_division=0) for a,b in zip(*predictions)])) for j,label in enumerate(TARGET_COLUMNS)}
    report={'candidate':args.candidate,'control':args.control,'seeds':args.seeds,'deltas':deltas,
        'mean_delta':float(np.mean(deltas)),'paired_row_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),
        'per_label_mean_f1_delta':per_label,'rows':len(y),
        'note':'Reused development screen. Thresholds remain fixed; interval conditions on fitted models and ignores seed/population/hyperparameter-selection uncertainty.'}
    path=Path(args.output)
    if path.exists():raise FileExistsError('Fresh report required')
    path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
