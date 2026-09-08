#!/usr/bin/env python3
"""Fixed full-OOF and full-refit FrozenViewHead geometry-v2 ablation."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('OPENBLAS_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ix(source,wanted):
    z=pd.Index(np.asarray(source).astype(str)).get_indexer(np.asarray(wanted).astype(str)); assert (z>=0).all(); return z
def infer(m,v,g):
    m.eval()
    with torch.inference_mode(): return np.concatenate([m(torch.from_numpy(v[i:i+64]),torch.from_numpy(g[i:i+64])).sigmoid().numpy() for i in range(0,len(v),64)]).astype(np.float32)
def normalize_block(raw, fit):
    """Fit imputation and scaling only on the outer training rows."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median=np.nanmedian(raw[fit],axis=0)
    median[~np.isfinite(median)]=0
    filled=np.where(np.isfinite(raw),raw,median)
    mean=filled[fit].mean(0,dtype=np.float64);std=np.maximum(filled[fit].std(0,dtype=np.float64),1e-6)
    return np.clip((filled-mean)/std,-10,10).astype(np.float32),median,mean,std
normalize_geometry = normalize_block
def train(v,raw,geom2,y,fit,pred,seed,arm,cfg,path,ids,held_fold):
    base,median,mean,std=normalize_block(raw,fit)
    aux,aux_median,aux_mean,aux_std=normalize_block(geom2,fit)
    if arm=='zero':aux[:]=0
    geom=np.column_stack([base,aux]).astype(np.float32)
    assert np.isfinite(geom).all()
    torch.manual_seed(seed);m=FrozenViewHead(2304,geom.shape[1],width=256);order=fit[torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).numpy()]
    pw=torch.from_numpy(np.sqrt((len(fit)-y[fit].sum(0))/np.maximum(y[fit].sum(0),1)).clip(.75,6).astype(np.float32));loader=DataLoader(TensorDataset(torch.from_numpy(v[order]),torch.from_numpy(geom[order]),torch.from_numpy(y[order])),batch_size=64,shuffle=False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=8);losses=[]
    for _ in range(6):
        m.train();total=0.
        for a,b,c in loader:
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(m(a,b),c,pos_weight=pw);assert torch.isfinite(loss);loss.backward();opt.step();total+=float(loss)*len(c)
        sched.step();losses.append(total/len(fit))
    p=infer(m,v[pred],geom[pred]);torch.save({'model':m.state_dict(),'raw_median':median,'raw_mean':mean,'raw_std':std,'geom2_median':aux_median,'geom2_mean':aux_mean,'geom2_std':aux_std,'arm':arm,'seed':seed,'training_ids':ids[fit].tolist(),'epochs':6,'scheduler_t_max':8,'held_fold':held_fold,'training_folds':[x for x in (0,1,2) if x!=held_fold] if held_fold is not None else [0,1,2],'raw_columns':cfg['raw_columns'],'checkpoint_source_sha256':cfg['checkpoint_source_sha256']},path)
    return p,{'training_rows':len(fit),'prediction_rows':len(pred),'losses':losses,'checkpoint':str(path),'checkpoint_sha256':sha(path)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);models=Path(c['models']);assert not (out/'results.json').exists() and not models.exists()
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    torch.set_num_threads(4);allgeo=np.load(c['geometry_v2'],allow_pickle=False);ids=pd.read_csv(c['train_legacy'],dtype=str,usecols=['item_id']).item_id.to_numpy(str);testids=pd.read_csv(c['test_ids'],dtype=str).item_id.to_numpy(str);allids=np.r_[ids,testids]
    gi=ix(allgeo['item_id'],allids);x=np.asarray(allgeo['features'][gi],np.float32);assert x.shape==(9633,26) and np.isfinite(np.nan_to_num(x)).all()
    train_raw=pd.read_csv(c['train_legacy'],dtype={'item_id':str}).set_index('item_id');test_raw=pd.read_csv(c['test_legacy'],dtype={'item_id':str}).set_index('item_id');cols=[z for z in train_raw.columns if z in test_raw and pd.api.types.is_numeric_dtype(train_raw[z]) and pd.api.types.is_numeric_dtype(test_raw[z])];raw=np.r_[train_raw.loc[ids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64),test_raw.loc[testids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64)];assert len(cols)>0 and cols==c['raw_columns']
    cache=Path(c['siglip_cache']);v=np.concatenate([np.asarray(np.load(cache/(s+'.npy'),mmap_mode='r')[ix(pd.read_csv(cache/(s+'_ids.csv'),dtype=str).item_id,w)],np.float32) for s,w in [('train',ids),('test',testids)]]);assert v.shape==(9633,6,2304)
    lab=pd.read_csv(c['labels'],dtype=str).set_index('item_id');fold=pd.read_csv(c['folds'],dtype=str).set_index('item_id').loc[ids,'fold'].to_numpy(np.int8);y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.float32);assert set(fold)=={0,1,2}
    out.mkdir(parents=True,exist_ok=True);models.mkdir();saved={'item_id':ids,'test_item_id':testids,'fold':fold};runs=[];start=time.monotonic()
    for outer in [0,1,2]+(['full'] if c.get('include_full_refit',False) else []):
      fit=np.arange(8964) if outer=='full' else np.flatnonzero(fold!=outer);pred=np.arange(8964,9633) if outer=='full' else np.flatnonzero(fold==outer)
      for seed in c['seeds']:
       for arm in ('zero','geom2'):
        p,r=train(v,raw,x,y,fit,pred,seed,arm,c,models/f'{arm}_{outer}_seed{seed}.pt',ids,None if outer=='full' else int(outer));r.update(fold=outer,seed=seed,arm=arm,raw_columns=cols);runs.append(r)
        key=f'{arm}_{"test" if outer=="full" else "oof"}_{seed}';saved.setdefault(key,np.full((669 if outer=='full' else 8964,11),np.nan,np.float32));saved[key][pred-(8964 if outer=='full' else 0)]=p
      (out/'training_progress.json').write_text(json.dumps(runs,indent=2)+'\n')
    for k,vv in saved.items():
      if '_oof_' in k or '_test_' in k:assert np.isfinite(vv).all() and ((vv>=0)&(vv<=1)).all()
    np.savez_compressed(out/'predictions.npz',**saved);(out/'results.json').write_text(json.dumps({'status':'completed','rows':8964,'test_rows':669,'full_refit':bool(c.get('include_full_refit',False)),'original_folds':[0,1,2],'runs':runs,'seconds':time.monotonic()-start,'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(a.config)},'predictions_sha256':sha(out/'predictions.npz'),'limitations':['Fixed reused development folds; calibration/ensemble evaluation is separate.']},indent=2)+'\n')
if __name__=='__main__':main()
