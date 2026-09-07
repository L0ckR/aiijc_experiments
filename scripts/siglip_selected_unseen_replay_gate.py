"""Fail-closed replay of selected SigLIP heads before unseen-object inference."""
from __future__ import annotations
import argparse, json, hashlib, copy, sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
sys.path.insert(0,str(Path.cwd()))
from src.frozen_view_head import FrozenViewHead
from src.metrics import enforce_quality_consistency

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def predict(m,x,g):
 m.eval();return np.concatenate([m(torch.from_numpy(x[i]),torch.from_numpy(g[i])).sigmoid().numpy() for i in np.array_split(np.arange(len(x)),49)])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());o,models=Path(c['output']),Path(c['models'])
 if (o/'results.json').exists() or models.exists():raise FileExistsError('fresh gate required')
 torch.set_num_threads(c['threads']);torch.set_num_interop_threads(1)
 man=json.loads(Path(c['manifest']).read_text());ids=sum((man['parts'][k]['ids'] for k in ('train','calibration','screen')),[])
 if [len(man['parts'][k]['ids']) for k in ('train','calibration','screen')]!=[1553,500,1021] or len(ids)!=3074 or len(set(ids))!=3074:raise ValueError('manifest')
 d=np.load(c['package'],allow_pickle=False);g=np.asarray(d['g'],np.float32);y=np.asarray(d['y'],np.float32)
 if d['ids'].astype(str).tolist()!=ids or g.shape!=(3074,766) or y.shape!=(3074,11):raise ValueError('package')
 ci=pd.read_csv(Path(c['cache'])/'train_ids.csv',dtype={'item_id':str}).item_id;pos=pd.Index(ci).get_indexer(ids);x=np.asarray(np.load(Path(c['cache'])/'train.npy',mmap_mode='r')[pos],np.float32)
 if not ci.is_unique or (pos<0).any() or x.shape!=(3074,6,2304):raise ValueError('cache')
 tr=np.arange(1553);pw=torch.from_numpy(np.sqrt((1553-y[tr].sum(0))/np.maximum(y[tr].sum(0),1)).clip(.75,6));o.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True);rows=[];saved={}
 for seed in c['seeds']:
  torch.manual_seed(seed);np.random.seed(seed);m=FrozenViewHead(2304,766)
  if seed==42: m.load_state_dict(torch.load(c['warm42'],map_location='cpu',weights_only=False)['model']);source='saved_warm_head'
  else:
   loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),torch.from_numpy(y[tr])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
   for _ in range(8):
    m.train()
    for xx,gg,yy in loader:
     opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(m(xx,gg),yy,pos_weight=pw);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
    sch.step()
   source='reconstructed_original_advancing_shuffle'
  p=predict(m,x,g);ref=np.load(c['selected'][str(seed)],allow_pickle=False);rp=np.asarray(ref['probabilities'],np.float32);bt=np.asarray(ref['thresholds'],np.float32);ba,br=float(ref['alpha']),str(ref['rule']);b=enforce_quality_consistency(p,ba,br)>=bt;rb=enforce_quality_consistency(rp,ba,br)>=bt;delta=float(np.max(np.abs(p-rp)))
  if delta>c['max_abs_tolerance'] or not np.array_equal(b,rb):raise AssertionError(f'replay failure seed{seed}: {delta}')
  checkpoint=models/f'selected_seed{seed}.pt';torch.save({'model':m.state_dict(),'seed':seed,'source':source,'raw_probability_max_abs_delta':delta,'binary_exact':True,'config':c},checkpoint)
  rows.append({'seed':seed,'source':source,'raw_probability_max_abs_delta':delta,'binary_exact':True,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint)});saved[f'probabilities_seed{seed}']=p
 np.savez_compressed(o/'replayed_selected_probabilities.npz',ids=np.asarray(ids),**saved)
 r={'status':'gate_passed','rows':rows,'unseen_inference_authorized':False,'source_sha256':{k:sha(v) for k,v in {'config':a.config,'runner':__file__,'manifest':c['manifest'],'package':c['package'],'cache_ids':str(Path(c['cache'])/'train_ids.csv'),'warm42':c['warm42'],'selected42':c['selected']['42'],'selected43':c['selected']['43']}.items()},'cpu_threads':c['threads'],'interop_threads':1};(o/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':main()
