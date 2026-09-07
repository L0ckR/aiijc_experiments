"""DINOv2-style cosine kNN voting adapted to multilabel six-view objects.

Source: https://github.com/facebookresearch/dinov2/blob/main/dinov2/eval/knn.py
No neural prediction blending. Train labels only enter the neighbor database.
"""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def vote(train, labels, query, k=20, temperature=.07):
    if not 1<=k<=len(train) or temperature<=0:raise ValueError('Invalid k/temperature')
    result=[]
    for start in range(0,len(query),128):
        similarities=unit(query[start:start+128])@unit(train).T
        neighbors=np.argsort(-similarities,axis=1,kind='stable')[:,:k]
        scores=np.take_along_axis(similarities,neighbors,axis=1)/temperature
        weights=np.exp(scores-scores.max(1,keepdims=True));weights/=weights.sum(1,keepdims=True)
        result.append((labels[neighbors]*weights[...,None]).sum(1))
    return np.concatenate(result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
    p.add_argument('--manifest',default='reports/feature_screen_v1/manifest.json')
    args=p.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    started=time.monotonic();cache=Path(args.cache)
    from src.pretrained_policy import require_open_weights
    require_open_weights(json.loads((cache/'config.json').read_text())['backbone'])
    manifest=json.loads(Path(args.manifest).read_text())
    ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
    meta=json.loads((cache/'train_complete.json').read_text())
    images=np.load(cache/'train.npy',mmap_mode='r')
    if not ids.is_unique or meta['rows']!=len(ids) or list(images.shape)!=meta['shape']:raise ValueError('Invalid cache')
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id')['fold']
    parts=[manifest['parts'][s]['ids'] for s in ['train','calibration','screen']]
    flat=sum(parts,[])
    if len(set(flat))!=len(flat):raise ValueError('Overlapping parts')
    if not (folds.loc[parts[0]]==2).all() or not (folds.loc[parts[1]+parts[2]]==1).all():raise ValueError('Wrong folds')
    positions=pd.Index(ids).get_indexer(flat)
    if (positions<0).any():raise ValueError('Missing IDs')
    views=np.array(images[positions],dtype=np.float32)
    # Object descriptor: average normalized per-view CLS/pretrained-pooled vectors.
    x=unit(unit(views[...,:views.shape[-1]//2]).mean(1))
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    y=labels.loc[flat,TARGET_COLUMNS].to_numpy(np.float32)
    n=len(parts[0]);c=len(parts[1]);probs=vote(x[:n],y[:n],x[n:])
    a,r,t,_=optimize_quality_blend(y[n:n+c],probs[:c])
    metrics=competition_score(y[n+c:],enforce_quality_consistency(probs[c:],a,r)>=t)
    report={'cache':args.cache,'k':20,'temperature':.07,'metrics':metrics,'seconds':time.monotonic()-started,
        'manifest':args.manifest,'source':'https://github.com/facebookresearch/dinov2/blob/main/dinov2/eval/knn.py',
        'note':'Adaptation: average six normalized pooled descriptors; multilabel weighted votes. Thresholds use calibration only; development screen, not final validation.'}
    out.mkdir(parents=True);(out/'results.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/'predictions.npz',probabilities=probs,thresholds=t,alpha=a,rule=r)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
