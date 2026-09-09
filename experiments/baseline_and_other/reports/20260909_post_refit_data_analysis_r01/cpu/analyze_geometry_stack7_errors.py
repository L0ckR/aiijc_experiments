#!/usr/bin/env python3
"""Descriptive, OOF-only geometry associations for nested stack-seven errors."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.tabular_pipeline import assemble, cleaned_geometry
from src.config import TARGET_COLUMNS

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def corr(x,z):
    ok=np.isfinite(x)&np.isfinite(z)
    return float(spearmanr(x[ok],z[ok]).statistic) if ok.sum()>=20 and np.unique(x[ok]).size>1 and np.unique(z[ok]).size>1 else None
def residual(x, conf):
    ok=np.isfinite(x)&np.isfinite(conf).all(1)
    out=np.full(len(x),np.nan); design=np.c_[np.ones(ok.sum()),conf[ok]]
    out[ok]=x[ok]-design@np.linalg.lstsq(design,x[ok],rcond=None)[0]
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--nested',type=Path,default=Path('experiments/ensembles/reports/20260908_nested_seven_producers_r02/evaluation/predictions.npz')); ap.add_argument('--data-root',type=Path,default=Path('data/AIC_data')); args=ap.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    with np.load(args.nested,allow_pickle=False) as z:
        ids=z['item_id'].astype(str); y=z['labels'].astype(np.int8); fold=z['outer_fold'].astype(int); p=z['stack7_probability']; b=z['stack7_binary'].astype(np.int8)
    frame,_,_=assemble(args.data_root,'train'); clean=cleaned_geometry(frame).loc[ids]
    raw=pd.read_csv(args.data_root/'train_features.csv',dtype={'item_id':str}).set_index('item_id').loc[ids]
    if not np.array_equal(raw.index.astype(str),ids) or not np.array_equal(clean.index.astype(str),ids): raise ValueError('ID alignment failure')
    # OOF errors only: quality false positive/negative and the five requested labels.
    events={'quality_true':y[:,10], 'quality_fp':((b[:,10]==1)&(y[:,10]==0)).astype(int), 'quality_fn':((b[:,10]==0)&(y[:,10]==1)).astype(int)}
    for name in ('open','partial','artifacts','intersection','noisy'): events[name]=y[:,TARGET_COLUMNS.index('OUTPUT:'+name)]
    conf=np.c_[np.log1p(np.maximum(raw.get('log_faces',0),0)),np.log1p(np.maximum(raw.get('log_vertices',0),0)),np.log1p(np.maximum(raw.get('surface_area',0),0)),y[:,:10]]
    groups={'raw87':raw.select_dtypes(include=[np.number]),'cleaned808':clean.select_dtypes(include=[np.number])}
    output={'schema':'descriptive_oof_geometry_associations_v1','rows':len(ids),'folds':sorted(np.unique(fold).tolist()),'stack_prediction':'nested r02 stack7 held-out OOF predictions','events':list(events),'groups':{},'limitations':['Associations are descriptive and can reflect mesh size, label co-occurrence, and feature missingness; they do not establish causal geometry mechanisms.','The same development corpus has informed prior model work; no association is a held-out selection criterion.'],'source_sha256':{'nested_predictions':sha(args.nested),'train_features':sha(args.data_root/'train_features.csv'),'train_topology':sha(args.data_root/'train_topology.csv'),'train_stat_v1':sha(args.data_root/'train_stat_v1.csv'),'runner':sha(__file__)}}
    for group,table in groups.items():
        records=[]
        for name,series in table.items():
            x=series.replace([np.inf,-np.inf],np.nan).to_numpy(float)
            xr=residual(x,conf)
            item={'feature':name,'zero_fraction':float(np.mean(np.isfinite(x)&(x==0))),'missing_fraction':float(np.mean(~np.isfinite(x))),'quantiles':{str(q):float(np.nanquantile(x,q)) for q in (.0,.25,.5,.75,1.0) if np.isfinite(x).any()},'events':{}}
            for event,z in events.items():
                byfold=[corr(x[fold==f],z[fold==f]) for f in range(3)]
                item['events'][event]={'spearman':corr(x,z),'size_label_adjusted_spearman':corr(xr,z),'fold_spearman':byfold,'fold_sign_stable':bool(all(v is not None and v>0 for v in byfold) or all(v is not None and v<0 for v in byfold))}
            records.append(item)
        output['groups'][group]=records
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__': main()
