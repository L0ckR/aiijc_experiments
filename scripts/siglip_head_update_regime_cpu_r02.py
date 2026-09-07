"""r02 correction: seed43 warm uses original shuffled DataLoader per epoch."""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ.setdefault(k,"4")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
sys.path.insert(0,str(Path.cwd()))
from scripts.siglip_head_update_regime_cpu import probabilities, qconf, sha
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out,models=Path(c['output']),Path(c['models'])
 if (out/'results.json').exists() or models.exists():raise FileExistsError('fresh run required')
 torch.set_num_threads(c['threads']);torch.set_num_interop_threads(1);started=time.monotonic();m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]);tr=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);ev=np.r_[cal,screen]
 if [len(m['parts'][x]['ids']) for x in ('train','calibration','screen')]!=[1553,500,1021]:raise ValueError('split')
 z=np.load(c['package']);g=np.asarray(z['g'],dtype=np.float32);y=np.asarray(z['y'],dtype=np.float32)
 if z['ids'].astype(str).tolist()!=ids or not np.array_equal(y,pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.float32)):raise ValueError('package labels')
 cache=Path(c['cache']);ci=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id;pos=pd.Index(ci).get_indexer(ids);x=np.asarray(np.load(cache/'train.npy',mmap_mode='r')[pos],dtype=np.float32)
 if (pos<0).any() or x.shape!=(3074,6,2304) or g.shape!=(3074,766):raise ValueError('cached features')
 pw=torch.from_numpy(np.sqrt((1553-y[tr].sum(0))/np.maximum(y[tr].sum(0),1)).clip(.75,6));out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True);records=[];saved={};hashes={'config':sha(a.config),'warm_seed42':sha(c['seed42_warm_checkpoint']),'source_r01_runner':sha(c['r01_runner']),'manifest':sha(c['manifest']),'package':sha(c['package']),'labels':sha(c['labels']),'cache_ids':sha(cache/'train_ids.csv'),'helper':sha('src/frozen_view_head.py')}
 for seed in c['seeds']:
  torch.manual_seed(seed);np.random.seed(seed);head=FrozenViewHead(2304,766)
  if seed==42:head.load_state_dict(torch.load(c['seed42_warm_checkpoint'],map_location='cpu',weights_only=False)['model']);warm_source='exact_saved_warm_head'
  else:
   # Exact original visual_lora_screen contract: one shuffled loader whose generator advances at each epoch.
   loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),torch.from_numpy(y[tr])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));opt=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
   for _ in range(8):
    head.train()
    for xx,gg,yy in loader:
     opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(head(xx,gg),yy,pos_weight=pw);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
    sch.step()
   warm_source='reconstructed_original_shuffle_per_epoch'
  warm=copy.deepcopy(head.state_dict());wp=probabilities(head,x,g,ev);wa,wr,wt,wcm=optimize_quality_blend(y[cal],wp[:500]);wb=enforce_quality_consistency(wp[500:],wa,wr)>=wt;wm=competition_score(y[screen],wb)
  if seed==42 and not np.array_equal(wp,np.load(c['seed42_cached_warm_predictions'])['probabilities']):raise AssertionError('seed42 parity')
  records.append({'seed':seed,'arm':'warm','warm_source':warm_source,'metrics':wm,'quality_ap':float(average_precision_score(y[screen,-1],wp[500:,-1])),'quality_confusion':qconf(y[screen,-1],wb[:,-1])});saved[f'warm_binary_seed{seed}']=wb
  order=tr[torch.randperm(1553,generator=torch.Generator().manual_seed(seed)).numpy()]
  for arm,r in c['arms'].items():
   h=FrozenViewHead(2304,766);h.load_state_dict(warm);torch.manual_seed(seed);loader=DataLoader(TensorDataset(torch.from_numpy(x[order]),torch.from_numpy(g[order]),torch.from_numpy(y[order])),batch_size=1,shuffle=False,generator=torch.Generator().manual_seed(seed));opt=torch.optim.AdamW(h.parameters(),lr=1e-4,weight_decay=.01);opt.zero_grad(set_to_none=True);steps=0
   for i,(xx,gg,yy) in enumerate(loader):
    gs=(i//r['accumulation'])*r['accumulation'];ge=min(gs+r['accumulation'],len(loader));rows=ge-gs;loss=nn.functional.binary_cross_entropy_with_logits(h(xx,gg),yy,pos_weight=pw);(loss/rows).backward()
    if (i+1)%r['accumulation']==0 or i+1==len(loader):nn.utils.clip_grad_norm_(h.parameters(),5);opt.step();opt.zero_grad(set_to_none=True);steps+=1
   if steps!=r['expected_updates']:raise AssertionError('update count')
   p=probabilities(h,x,g,ev);aa,rr,tt,cm=optimize_quality_blend(y[cal],p[:500]);b=enforce_quality_consistency(p[500:],aa,rr)>=tt;met=competition_score(y[screen],b);path=models/f'{arm}_{seed}.pt';torch.save({'model':h.state_dict(),'warm_source':warm_source,'steps':steps},path)
   records.append({'seed':seed,'arm':arm,'training':{'microbatch':1,'accumulation':r['accumulation'],'optimizer_steps':steps,'same_fixed_order':True,'final_window_rows':17 if r['accumulation']==64 else 1},'metrics':met,'score_delta_vs_warm':met['score']-wm['score'],'quality_f1_delta_vs_warm':met['quality_f1']-wm['quality_f1'],'quality_ap':float(average_precision_score(y[screen,-1],p[500:,-1])),'quality_confusion':qconf(y[screen,-1],b[:,-1]),'model_sha256':sha(path)});saved[f'{arm}_binary_seed{seed}']=b
   np.savez_compressed(out/f'{arm}_{seed}.npz',ids=np.asarray(ids)[ev],labels=y[ev],probabilities=p,screen_binary=b,alpha=aa,rule=rr,thresholds=tt)
 paired=[]
 for arm in c['arms']:
  rows=[]
  for seed in c['seeds']:
   rng=np.random.default_rng(c['bootstrap_seed']+seed);d=[]
   for _ in range(c['bootstrap_draws']):
    ix=rng.integers(0,1021,1021);d.append(competition_score(y[screen][ix],saved[f'{arm}_binary_seed{seed}'][ix])['score']-competition_score(y[screen][ix],saved[f'warm_binary_seed{seed}'][ix])['score'])
   rows.append({'seed':seed,'paired_bootstrap95':np.quantile(d,[.025,.975]).tolist()})
  paired.append({'arm':arm,'per_seed':rows})
 np.savez_compressed(out/'predictions.npz',ids=np.asarray(ids)[ev],labels=y[ev],**saved);result={'status':'completed','correction_of':'20260907_siglip_head_update_regime_cpu_r01','protocol':'r02 preserves r01 extra-epoch arms but corrects seed43 warm construction to original visual_lora_screen shuffled DataLoader whose generator advances every epoch. Both extra arms are microbatch1; acc4 vs acc64 changes accumulation/update count together.','rows':{'train':1553,'calibration':500,'screen':1021},'records':records,'paired':paired,'source_sha256':hashes,'elapsed_seconds':time.monotonic()-started};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
