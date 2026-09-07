#!/usr/bin/env python3
"""Matched frozen-SigLIP head screen: zero40 control versus surface-boundary40."""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def decompose(y,b,p):
 total=float(y[:,:10].sum());out={}
 for j,name in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],b[:,j],zero_division=0));support=int(y[:,j].sum())
  out[name]={'f1':f,'AP':float(average_precision_score(y[:,j],p[:,j])),'support':support,'score_contribution':float(10*f if j==10 else 10*f*support/total)}
 q=y[:,-1];z=b[:,-1]
 return out,{'tp':int(((q==1)&z).sum()),'fp':int(((q==0)&z).sum()),'fn':int(((q==1)&~z).sum()),'tn':int(((q==0)&~z).sum())}
def fast_score(y,b):
 y=np.asarray(y,np.float64);b=np.asarray(b,np.float64);tp=(y*b).sum(0);fp=((1-y)*b).sum(0);fn=(y*(1-b)).sum(0);f=2*tp/np.maximum(2*tp+fp+fn,1);w=y[:,:10].sum(0)
 return float(10*(f[-1]+(f[:10]*w).sum()/max(w.sum(),1)))
def bootstrap(y,a,b,seed):
 rng=np.random.default_rng(seed);d=np.empty(1000,np.float64)
 for i in range(1000):
  ix=rng.integers(0,len(y),len(y));d[i]=fast_score(y[ix],a[ix])-fast_score(y[ix],b[ix])
 return np.quantile(d,[.025,.975]).tolist()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);models=Path(c['models'])
 if any((out/x).exists() for x in ('results.json','partial_results.json','predictions.npz','surface_scaler.npz')) or models.exists():raise FileExistsError('fresh output required')
 out.mkdir(parents=True,exist_ok=True)
 pinned={str(k):str(v) for k,v in c.get('input_sha256',{}).items()};cache=Path(c['image_cache'])
 needed={c['manifest'],c['geometry_package'],c['surface_cache'],c['labels'],str(cache/'train_ids.csv'),str(cache/'train.npy')}
 if not needed.issubset(pinned):raise ValueError('input_sha256 misses '+str(sorted(needed-set(pinned))))
 for path,h in pinned.items():
  if len(h)!=64 or sha(path)!=h:raise ValueError('source hash mismatch '+path)
 m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[])
 if [len(m['parts'][x]['ids']) for x in ('train','calibration','screen')]!=[1553,500,1021] or len(ids)!=len(set(ids)):raise ValueError('manifest contract')
 ci=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id.tolist();pos=pd.Index(ci).get_indexer(ids)
 if len(ci)!=len(set(ci)) or (pos<0).any():raise ValueError('SigLIP cache IDs incomplete/nonunique')
 raw=np.load(cache/'train.npy',mmap_mode='r');v=np.asarray(raw[pos],np.float32)
 if v.shape!=(3074,6,2304) or not np.isfinite(v).all():raise ValueError('SigLIP cache contract')
 z=np.load(c['geometry_package'],allow_pickle=False);g=np.asarray(z['g'],np.float32);y=np.asarray(z['y'],np.float32)
 if not {'ids','g','y'}.issubset(z.files) or z['ids'].astype(str).tolist()!=ids or g.shape!=(3074,766) or y.shape!=(3074,11) or not np.isfinite(g).all() or not np.isin(y,[0,1]).all():raise ValueError('geometry package contract')
 canonical=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 if not np.array_equal(y,canonical):raise ValueError('packaged targets differ from canonical labels')
 s=np.load(c['surface_cache'],allow_pickle=False);x=np.asarray(s['features'],np.float32)
 if not {'item_id','features'}.issubset(s.files) or s['item_id'].astype(str).tolist()!=ids or x.shape!=(3074,40) or not np.isfinite(x).all():raise ValueError('surface cache contract')
 tr=np.arange(1553);ca=np.arange(1553,2053);sc=np.arange(2053,3074);mean=x[tr].mean(0,dtype=np.float64);std=x[tr].std(0,dtype=np.float64);std=np.maximum(std,1e-6);x=np.clip((x-mean)/std,-10,10).astype(np.float32)
 np.savez(out/'surface_scaler.npz',mean=mean,std=std,clip=np.asarray([-10.,10.]),fit_ids=np.asarray(ids[:1553]))
 positive=y[tr].sum(0);pw=torch.from_numpy(np.sqrt((len(tr)-positive)/np.maximum(positive,1)).clip(.75,6));models.mkdir();records=[];saved={};started=time.monotonic();torch.set_num_threads(int(c['threads']))
 for seed in c['seeds']:
  order=tr[torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed)).numpy()];torch.manual_seed(seed);prototype=FrozenViewHead(2304,806,width=int(c['width']));initial=copy.deepcopy(prototype.state_dict())
  for arm,aux in [('zero40',np.zeros_like(x)),('surface40',x)]:
   model=FrozenViewHead(2304,806,width=int(c['width']));model.load_state_dict(initial);torch.manual_seed(seed)
   ga=np.column_stack([g,aux]).astype(np.float32);loader=DataLoader(TensorDataset(torch.from_numpy(v[order]),torch.from_numpy(ga[order]),torch.from_numpy(y[order])),batch_size=int(c['batch_size']),shuffle=False)
   opt=torch.optim.AdamW(model.parameters(),lr=float(c['lr']),weight_decay=float(c['weight_decay']));sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,int(c['epochs']));best=(-float('inf'),None,None)
   for epoch in range(int(c['epochs'])):
    model.train()
    for bv,bg,by in loader:
     opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(bv,bg),by,pos_weight=pw)
     if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
     loss.backward();opt.step()
    sch.step();model.eval()
    with torch.inference_mode():q=model(torch.from_numpy(v[ca]),torch.from_numpy(ga[ca])).sigmoid().numpy()
    aa,rr,tt,_=optimize_quality_blend(y[ca],q);score=competition_score(y[ca],enforce_quality_consistency(q,aa,rr)>=tt)['score']
    if score>best[0]:best=(score,copy.deepcopy(model.state_dict()),epoch+1)
   model.load_state_dict(best[1]);model.eval()
   with torch.inference_mode():pall=np.concatenate([model(torch.from_numpy(v[ix]),torch.from_numpy(ga[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[ca,sc],25)])
   aa,rr,tt,cm=optimize_quality_blend(y[ca],pall[:500]);binary=enforce_quality_consistency(pall[500:],aa,rr)>=tt;metric=competition_score(y[sc],binary);per,qdiag=decompose(y[sc],binary,pall[500:])
   ck=models/f'{arm}_seed{seed}.pt';torch.save({'model':model.state_dict(),'initial_state':initial,'seed':seed,'arm':arm,'selected_epoch':best[2],'config':c},ck)
   rec={'seed':seed,'arm':arm,'metrics':metric,'selected_epoch_cal':best[2],'per_label':per,'quality_confusion':qdiag,'calibration':{'alpha':float(aa),'rule':rr,'thresholds':tt.tolist(),'metrics':cm},'checkpoint_sha256':sha(ck)};records.append(rec);saved[f'{arm}_p_{seed}']=pall;saved[f'{arm}_b_{seed}']=binary.astype(np.uint8);(out/'partial_results.json').write_text(json.dumps({'records':records},indent=2)+'\n')
 np.savez_compressed(out/'predictions.npz',ids=np.asarray(ids[1553:]),labels=y[1553:],**saved);paired=[]
 for seed in c['seeds']:
  zero=next(r for r in records if r['seed']==seed and r['arm']=='zero40');surf=next(r for r in records if r['seed']==seed and r['arm']=='surface40');b0=saved[f'zero40_b_{seed}'];b1=saved[f'surface40_b_{seed}'];paired.append({'seed':seed,'delta_surface40_minus_zero40':surf['metrics']['score']-zero['metrics']['score'],'conditional_bootstrap1000_95':bootstrap(y[sc],b1,b0,20260907+seed),'changed_cells':int((b1!=b0).sum())})
 hashes={'runner':sha(__file__),'config':sha(a.config),**{p:sha(p) for p in pinned},'surface_scaler':sha(out/'surface_scaler.npz')}
 (out/'results.json').write_text(json.dumps({'status':'completed','rows':1021,'records':records,'paired':paired,'source_sha256':hashes,'seconds':time.monotonic()-started,'protocol':'Matched zero40 vs standardized surface40; same SigLIP cache, g766, initialization, order, optimizer and seed.','limitations':['Screen1021 is reused development data.']},indent=2)+'\n')
if __name__=='__main__':main()
