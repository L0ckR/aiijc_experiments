#!/usr/bin/env python3
"""Fixed all-train/test-only refit for zero, geom2 and global_geom2 arms."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('OPENBLAS_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ix(source,wanted):
    out=pd.Index(np.asarray(source).astype(str)).get_indexer(np.asarray(wanted).astype(str));assert (out>=0).all();return out
def normalize(raw,fit):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); med=np.nanmedian(raw[fit],axis=0)
    med[~np.isfinite(med)]=0; filled=np.where(np.isfinite(raw),raw,med); mean=filled[fit].mean(0,dtype=np.float64);std=np.maximum(filled[fit].std(0,dtype=np.float64),1e-6)
    return np.clip((filled-mean)/std,-10,10).astype(np.float32),med,mean,std
def infer(model,v,g):
    model.eval()
    with torch.inference_mode():return np.concatenate([model(torch.from_numpy(v[i:i+64]),torch.from_numpy(g[i:i+64])).sigmoid().numpy() for i in range(0,len(v),64)]).astype(np.float32)
def assert_saved_checkpoint(path, seed, arm, cfg, trainids, raw_width, geom2_width):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    recipe = cfg['training_recipe']
    assert saved['arm'] == arm and saved['seed'] == int(seed)
    assert saved['epochs'] == recipe['epochs'] and saved['scheduler_t_max'] == recipe['scheduler_t_max']
    assert saved['held_fold'] is None and saved['training_folds'] == [0, 1, 2]
    assert saved['training_ids'] == trainids.tolist()
    assert saved['raw_columns'] == cfg['raw_columns'] and saved['global_local_columns'] == cfg['global_local_columns']
    for prefix, width in (('raw', raw_width), ('geom2', geom2_width)):
        for suffix in ('median', 'mean', 'std'):
            value = np.asarray(saved[f'{prefix}_{suffix}'])
            assert value.shape == (width,) and np.isfinite(value).all()
        assert (np.asarray(saved[f'{prefix}_std']) > 0).all()


def fit_arm(v,raw,geom2,y,seed,arm,cfg,path,trainids):
    fit=np.arange(len(trainids));base,raw_med,raw_mean,raw_std=normalize(raw,fit);aux,gmed,gmean,gstd=normalize(geom2,fit)
    if arm=='zero': aux[:]=0
    g=np.column_stack([base,aux]).astype(np.float32);assert np.isfinite(g).all()
    torch.manual_seed(seed);m=FrozenViewHead(2304,g.shape[1],width=256)
    order=fit[torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).numpy()]
    pw=torch.from_numpy(np.sqrt((len(fit)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32))
    loader=DataLoader(TensorDataset(torch.from_numpy(v[order]),torch.from_numpy(g[order]),torch.from_numpy(y[order])),batch_size=64,shuffle=False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=8);losses=[]
    for _ in range(6):
        m.train();total=0.
        for image,meta,label in loader:
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(m(image,meta),label,pos_weight=pw);assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.detach().item()*len(label)
        sch.step();losses.append(total/len(fit))
    p=infer(m,v[len(trainids):],g[len(trainids):]); assert p.shape==(669,11) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    torch.save({'model':m.state_dict(),'raw_median':raw_med,'raw_mean':raw_mean,'raw_std':raw_std,'geom2_median':gmed,'geom2_mean':gmean,'geom2_std':gstd,'arm':arm,'seed':int(seed),'training_ids':trainids.tolist(),'epochs':6,'scheduler_t_max':8,'held_fold':None,'training_folds':[0,1,2],'raw_columns':cfg['raw_columns'],'global_local_columns':cfg['global_local_columns'],'checkpoint_source_sha256':cfg['checkpoint_source_sha256']},path)
    assert_saved_checkpoint(path, seed, arm, cfg, trainids, raw.shape[1], geom2.shape[1])
    return p,{'arm':arm,'seed':int(seed),'training_rows':int(len(trainids)),'prediction_rows':int(len(p)),'losses':losses,'checkpoint':str(path),'checkpoint_sha256':sha(path)}
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--config',type=Path,required=True);args=pa.parse_args();c=json.loads(args.config.read_text());out=Path(c['output']);models=Path(c['models']);assert not (out/'results.json').exists() and not models.exists()
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    torch.set_num_threads(4)
    recipe = c['training_recipe']
    assert recipe == {'epochs': 6, 'scheduler_t_max': 8, 'width': 256, 'batch_size': 64, 'learning_rate': 0.0005, 'weight_decay': 0.01, 'pos_weight': 'sqrt clipped [.75,6]', 'order': 'seeded torch.randperm; DataLoader shuffle false'}
    reference = json.loads(Path(c['base_recipe_config']).read_text())
    for key in ('geometry_v2','train_legacy','test_legacy','test_ids','siglip_cache','labels','folds','raw_columns','global_local_columns','global_cache','seeds'):
        assert reference[key] == c[key], key
    trainids=pd.read_csv(c['train_legacy'],dtype=str,usecols=['item_id']).item_id.to_numpy(str);testids=pd.read_csv(c['test_ids'],dtype=str).item_id.to_numpy(str);ids=np.r_[trainids,testids];assert len(ids)==9633 and len(set(ids))==9633
    tr=pd.read_csv(c['train_legacy'],dtype={'item_id':str}).set_index('item_id');te=pd.read_csv(c['test_legacy'],dtype={'item_id':str}).set_index('item_id');cols=[x for x in tr if x in te and pd.api.types.is_numeric_dtype(tr[x]) and pd.api.types.is_numeric_dtype(te[x])];assert cols==c['raw_columns']
    raw=np.r_[tr.loc[trainids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64),te.loc[testids,cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64)]
    glob=np.load(c['global_cache'],allow_pickle=False);gx=np.asarray(glob['features'][ix(glob['item_id'],ids)],np.float64);names=glob['feature_names'].astype(str).tolist();local=[x for x in cols if x.startswith('local_')];assert local==c['global_local_columns'] and len(local)==357
    li=np.array([cols.index(x) for x in local]);gi=np.array([names.index(x) for x in local]);unaff=np.asarray(glob['unaffected_legacy_copy'][ix(glob['item_id'],ids)],bool);assert unaff.sum()==c['expected_unaffected_rows'];assert np.allclose(raw[unaff][:,li],gx[unaff][:,gi],rtol=0,atol=0,equal_nan=True)
    raw_global=raw.copy();raw_global[:,li]=gx[:,gi]
    geom=np.load(c['geometry_v2'],allow_pickle=False);geom2=np.asarray(geom['features'][ix(geom['item_id'],ids)],np.float32);assert geom2.shape==(9633,26)
    cache=Path(c['siglip_cache']);v=np.concatenate([np.asarray(np.load(cache/(s+'.npy'),mmap_mode='r')[ix(pd.read_csv(cache/(s+'_ids.csv'),dtype=str).item_id,w)],np.float32) for s,w in [('train',trainids),('test',testids)]]);assert v.shape==(9633,6,2304)
    label_frame=pd.read_csv(c['labels'],dtype=str)
    assert label_frame.item_id.is_unique and set(label_frame.item_id.astype(str)) == set(trainids) and len(label_frame) == len(trainids)
    y=label_frame.set_index('item_id').loc[trainids,TARGET_COLUMNS].to_numpy(np.float32)
    assert np.isfinite(y).all() and np.isin(y, [0., 1.]).all()
    out.mkdir(parents=True,exist_ok=True);models.mkdir();save={'item_id':testids};runs=[];started=time.monotonic()
    for seed in c['seeds']:
        for arm in ('zero','geom2','global_geom2'):
            armraw=raw_global if arm=='global_geom2' else raw
            p,row=fit_arm(v,armraw,geom2,y,seed,arm,c,models/f'{arm}_full_seed{seed}.pt',trainids);save[f'{arm}_test_{seed}']=p;runs.append(row)
            (out/'training_progress.json').write_text(json.dumps(runs,indent=2)+'\n')
    for seed in c['seeds']:
        for arm in ('zero','geom2','global_geom2'):assert np.isfinite(save[f'{arm}_test_{seed}']).all()
    np.savez_compressed(out/'predictions.npz',**save)
    (out/'results.json').write_text(json.dumps({'status':'completed','train_rows':8964,'test_rows':669,'runs':runs,'seconds':time.monotonic()-started,'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(args.config)},'predictions_sha256':sha(out/'predictions.npz'),'limitations':['Test-only producer; no labels, local score, calibration, threshold selection or export.']},indent=2)+'\n')
if __name__=='__main__':main()
