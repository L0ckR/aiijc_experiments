#!/usr/bin/env python3
"""Independent label-blind replay gate for geometry/global full-refit checkpoints."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frozen_view_head import FrozenViewHead

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ix(source, wanted):
    ans=pd.Index(np.asarray(source).astype(str)).get_indexer(np.asarray(wanted).astype(str));assert (ans>=0).all();return ans
def apply(raw, median, mean, std):
    median=np.asarray(median);mean=np.asarray(mean);std=np.asarray(std)
    assert raw.shape[1]==len(median)==len(mean)==len(std) and np.isfinite(median).all() and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()
    return np.clip((np.where(np.isfinite(raw),raw,median)-mean)/std,-10,10).astype(np.float32)
def infer(model, visual, geo):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(visual[i:i+64]),torch.from_numpy(geo[i:i+64])).sigmoid().numpy() for i in range(0,len(visual),64)]).astype(np.float32)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    c=json.loads(args.config.read_text())
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    assert not args.output.exists()
    trainids=pd.read_csv(c['train_legacy'],dtype=str,usecols=['item_id']).item_id.to_numpy(str);testids=pd.read_csv(c['test_ids'],dtype=str).item_id.to_numpy(str);ids=np.r_[trainids,testids]
    tr=pd.read_csv(c['train_legacy'],dtype={'item_id':str}).set_index('item_id');te=pd.read_csv(c['test_legacy'],dtype={'item_id':str}).set_index('item_id');cols=[x for x in tr if x in te and pd.api.types.is_numeric_dtype(tr[x]) and pd.api.types.is_numeric_dtype(te[x])];assert cols==c['raw_columns']
    raw=np.r_[tr.loc[trainids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64),te.loc[testids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64)]
    glob=np.load(c['global_cache'],allow_pickle=False);gx=np.asarray(glob['features'][ix(glob['item_id'],ids)],np.float64);names=glob['feature_names'].astype(str).tolist();local=[x for x in cols if x.startswith('local_')];assert local==c['global_local_columns']
    li=np.array([cols.index(x) for x in local]);gi=np.array([names.index(x) for x in local]);unaff=np.asarray(glob['unaffected_legacy_copy'][ix(glob['item_id'],ids)],bool);assert np.allclose(raw[unaff][:,li],gx[unaff][:,gi],rtol=0,atol=0,equal_nan=True)
    raw_global=raw.copy();raw_global[:,li]=gx[:,gi]
    geom=np.load(c['geometry_v2'],allow_pickle=False);geom2=np.asarray(geom['features'][ix(geom['item_id'],ids)],np.float32)
    cache=Path(c['siglip_cache'])
    visual=np.concatenate([
        np.asarray(np.load(cache / (split + '.npy'), mmap_mode='r')[ix(pd.read_csv(cache / (split + '_ids.csv'), dtype=str).item_id, wanted)], np.float32)
        for split, wanted in [('train', trainids), ('test', testids)]
    ])
    assert visual.shape==(9633,6,2304)
    stored=np.load(Path(c['output'])/'predictions.npz',allow_pickle=False);assert np.array_equal(stored['item_id'],testids)
    records=[]
    for seed in c['seeds']:
      for arm in ('zero','geom2','global_geom2'):
        path=Path(c['models'])/f'{arm}_full_seed{seed}.pt';d=torch.load(path,map_location='cpu',weights_only=False)
        assert d['arm']==arm and d['seed']==seed and d['training_ids']==trainids.tolist() and d['epochs']==6 and d['scheduler_t_max']==8
        block=raw_global if arm=='global_geom2' else raw
        base=apply(block,d['raw_median'],d['raw_mean'],d['raw_std']);aux=apply(geom2,d['geom2_median'],d['geom2_mean'],d['geom2_std'])
        if arm=='zero':aux[:]=0
        g=np.column_stack([base,aux]).astype(np.float32);m=FrozenViewHead(2304,g.shape[1],width=256);m.load_state_dict(d['model']);p=infer(m,visual[len(trainids):],g[len(trainids):]);saved=stored[f'{arm}_test_{seed}'];delta=float(np.abs(p-saved).max());assert delta<=1e-6,(arm,seed,delta)
        records.append({'arm':arm,'seed':int(seed),'checkpoint_sha256':sha(path),'max_abs_delta':delta})
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps({'status':'PASS','label_free':True,'records':records,'config_sha256':sha(args.config),'replayer_sha256':sha(__file__)},indent=2)+'\n')
if __name__=='__main__':main()
