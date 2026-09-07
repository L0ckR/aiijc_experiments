#!/usr/bin/env python3
"""Fixed matched 6-vs-12 head comparison on one native DINO feature cache."""
from __future__ import annotations
import argparse,copy,hashlib,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def decomposition(y,b):
 from sklearn.metrics import f1_score
 total=float(y[:,:10].sum());out={}
 for j,name in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],b[:,j],zero_division=0));support=int(y[:,j].sum())
  out[name]={'f1':f,'support':support,'score_contribution':float(10*f if j==10 else 10*f*support/total)}
 return out
def score_fast(y,b):
 tp=(y*b).sum(0);fp=((1-y)*b).sum(0);fn=(y*(1-b)).sum(0);f=2*tp/np.maximum(2*tp+fp+fn,1);w=y[:,:10].sum(0)
 return float(10*(f[-1]+(f[:10]*w).sum()/max(w.sum(),1)))
def paired_bootstrap(y,a,b,seed):
 rng=np.random.default_rng(seed);d=np.empty(1000)
 for i in range(1000):
  ix=rng.integers(0,len(y),len(y));d[i]=score_fast(y[ix],a[ix])-score_fast(y[ix],b[ix])
 return np.quantile(d,[.025,.975]).tolist()
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);models=Path(c['models'])
 if any((out/x).exists() for x in ('results.json','partial_results.json','predictions.npz')) or models.exists():raise FileExistsError('fresh output required')
 out.mkdir(parents=True,exist_ok=True)
 pinned={str(k):str(v) for k,v in c.get('input_sha256',{}).items()}
 if not pinned:raise ValueError('input_sha256 required')
 needed={str(Path(c['manifest'])),str(Path(c['labels'])),str(Path(c['geometry_package'])),str(Path(c['feature_cache'])/'complete.json'),str(Path(c['feature_cache'])/'ids.csv'),str(Path(c['feature_cache'])/'features.npy')}
 if not needed.issubset(pinned):raise ValueError('input_sha256 misses required inputs: '+str(sorted(needed-set(pinned))))
 for path,expected in pinned.items():
  if len(expected)!=64 or sha(path)!=expected:raise ValueError('source hash mismatch '+path)
 m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[])
 if [len(m['parts'][x]['ids']) for x in ('train','calibration','screen')]!=[1553,500,1021]:raise ValueError('manifest split changed')
 cache=Path(c['feature_cache']);cm=json.loads((cache/'complete.json').read_text());ci=pd.read_csv(cache/'ids.csv').item_id.astype(str).tolist()
 if ci!=ids or cm.get('shape')!=[3074,12,2048] or cm.get('views')!=12:raise ValueError('need exact aligned native 12-view [3074,12,2048] cache')
 raw=np.load(cache/'features.npy',mmap_mode='r');views=np.asarray(raw,np.float32)
 if views.shape!=(3074,12,2048) or not np.isfinite(views).all():raise ValueError('bad DINO cache')
 package=np.load(c['geometry_package'],allow_pickle=False);g=np.asarray(package['g'],np.float32);y=np.asarray(package['y'],np.float32)
 if not {'ids','g','y'}.issubset(package.files) or g.shape!=(3074,766) or y.shape!=(3074,11) or package['ids'].astype(str).tolist()!=ids or not np.isfinite(g).all() or not np.isin(y,[0,1]).all():raise ValueError('geometry package mismatch')
 canonical=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 if not np.array_equal(y,canonical):raise ValueError('packaged targets differ from canonical labels')
 train=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);positive=y[train].sum(0);pw=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1)).clip(.75,6));models.mkdir();records=[];saved={};started=time.monotonic();torch.set_num_threads(int(c['threads']))
 for seed in c['seeds']:
  order=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(seed)).numpy()];torch.manual_seed(seed);base=FrozenViewHead(2048,766,width=256);initial=copy.deepcopy(base.state_dict())
  for arm,nviews in (('six',6),('twelve',12)):
   x=views[:,:nviews];model=FrozenViewHead(2048,766,width=256);model.load_state_dict(initial);torch.manual_seed(seed)
   loader=DataLoader(TensorDataset(torch.from_numpy(x[order]),torch.from_numpy(g[order]),torch.from_numpy(y[order])),batch_size=64,shuffle=False)
   opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8);best_score=-float('inf');best_state=None;best_epoch=None
   for epoch in range(8):
    model.train()
    for bx,bg,by in loader:
     opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(bx,bg),by,pos_weight=pw)
     if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
     loss.backward();opt.step()
    sched.step()
    model.eval()
    with torch.inference_mode(): cal_p=model(torch.from_numpy(x[cal]),torch.from_numpy(g[cal])).sigmoid().numpy()
    ca,cr,ct,_=optimize_quality_blend(y[cal],cal_p);cal_score=competition_score(y[cal],enforce_quality_consistency(cal_p,ca,cr)>=ct)['score']
    if cal_score>best_score: best_score=cal_score;best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict())
   model.load_state_dict(best_state);model.eval()
   with torch.inference_mode(): prob=np.concatenate([model(torch.from_numpy(x[z]),torch.from_numpy(g[z])).sigmoid().numpy() for z in np.array_split(np.r_[cal,screen],25)])
   alpha,rule,thr,calm=optimize_quality_blend(y[cal],prob[:500]);binary=(enforce_quality_consistency(prob[500:],alpha,rule)>=thr);metric=competition_score(y[screen],binary);ap={k:float(average_precision_score(y[screen,i],prob[500:,i])) for i,k in enumerate(TARGET_COLUMNS)}
   ck=models/f'{arm}_seed{seed}.pt';torch.save({'model':model.state_dict(),'seed':seed,'views':nviews,'initial_state':initial,'config':c},ck)
   rec={'seed':seed,'arm':arm,'views':nviews,'metrics':metric,'quality_ap':ap[TARGET_COLUMNS[-1]],'per_label_ap':ap,'per_label':decomposition(y[screen],binary),'quality_confusion':{'tp':int(((y[screen,-1]==1)&binary[:,-1]).sum()),'fp':int(((y[screen,-1]==0)&binary[:,-1]).sum()),'fn':int(((y[screen,-1]==1)&~binary[:,-1]).sum()),'tn':int(((y[screen,-1]==0)&~binary[:,-1]).sum())},'calibration':{'alpha':float(alpha),'rule':rule,'thresholds':thr.tolist(),'metrics':calm},'selected_epoch_by_calibration':best_epoch,'checkpoint_sha256':sha(ck)};records.append(rec);saved[f'{arm}_p_{seed}']=prob;saved[f'{arm}_b_{seed}']=binary.astype(np.uint8);(out/'partial_results.json').write_text(json.dumps({'records':records},indent=2))
 np.savez_compressed(out/'predictions.npz',ids=np.asarray(ids[1553:]),labels=y[1553:],**saved)
 paired=[]
 for seed in c['seeds']:
  a6=next(x for x in records if x['seed']==seed and x['arm']=='six');a12=next(x for x in records if x['seed']==seed and x['arm']=='twelve');b6=saved[f'six_b_{seed}'];b12=saved[f'twelve_b_{seed}'];trans={name:{'zero_to_one':int(((b6[:,j]==0)&(b12[:,j]==1)).sum()),'one_to_zero':int(((b6[:,j]==1)&(b12[:,j]==0)).sum())} for j,name in enumerate(TARGET_COLUMNS)};paired.append({'seed':seed,'score_delta_12_minus_6':a12['metrics']['score']-a6['metrics']['score'],'quality_ap_delta':a12['quality_ap']-a6['quality_ap'],'conditional_bootstrap1000_95':paired_bootstrap(y[screen],b12,b6,20260907+seed),'changed_cells':int((b12!=b6).sum()),'transitions':trans})
 (out/'results.json').write_text(json.dumps({'status':'completed','records':records,'paired':paired,'source_hashes':{'runner':sha(__file__),'config':sha(a.config),**{path:sha(path) for path in pinned}},'training_recipe':{'epochs':8,'batch_size':64,'learning_rate':0.0005,'weight_decay':0.01,'scheduler':'CosineAnnealingLR T_max=8','loss':'BCEWithLogits sqrt positive weights clipped [.75,6]','epoch_selection':'calibration500 score only'},'geometry_contract':'pre-standardized train-only and clipped [-10,10] in pinned package','seconds':time.monotonic()-started,'limitations':['Screen1021 is reused development data, not independent validation.','Comparison isolates added views within this fixed same-cache head protocol.']},indent=2)+'\n')
if __name__=='__main__':main()
