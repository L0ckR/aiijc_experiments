"""Bounded exact label-powerset residual head, CPU, fixed historical screen.
Train-fitted categorical prior, learned objectwise unary potentials and global
pair potentials. Independent control uses the identical neural backbone head.
No validation labels in training/prior/scalers; not pristine after historical selection.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from scripts.screen_feature_ideas import screening_split,masked_geometry

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',default='reports/single19_head_joint');ap.add_argument('--expanded',action='store_true');ap.add_argument('--seeds',nargs='+',type=int,default=[42,43]);args=ap.parse_args()
 torch.set_num_threads(3);start=time.monotonic();out=Path(args.output);out.mkdir(exist_ok=False)
 root=Path('data/AIC_data');cache=Path('data/siglip2_so400m384')
 labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id')
 ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
 y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
 parts=screening_split(y,folds,expanded=args.expanded);chosen=np.concatenate(parts)
 tr,cal,screen=np.split(np.arange(len(chosen)),[len(parts[0]),len(parts[0])+len(parts[1])]);y=y[chosen]
 x=torch.from_numpy(np.array(np.load(cache/'train.npy',mmap_mode='r')[chosen],dtype=np.float32))
 frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids.iloc[chosen]]
 cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
 g=frame.fillna(median).to_numpy(np.float32);mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10)
 selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];g=torch.from_numpy(masked_geometry(g,cleaner.columns,selected));target=torch.from_numpy(y)
 states=((torch.arange(1024)[:,None]>>torch.arange(10))&1).float();states=torch.cat([states,(states.sum(1)==0).float()[:,None]],1)
 codes=(target[:,:10].long()*(2**torch.arange(10))).sum(1)
 counts=torch.bincount(codes[tr],minlength=1024).float();logprior=((counts+.1)/(len(tr)+102.4)).log()
 pi,pj=torch.triu_indices(10,10,offset=1);pair=states[:,pi]*states[:,pj]
 assert torch.equal(states[codes],target)
 assert all(folds[p].min()==folds[p].max() for p in parts)
 (out/'manifest.json').write_text(json.dumps({'parts':{n:ids.iloc[p].tolist() for n,p in zip(['train','calibration','screen'],parts)},'states':1024,'quality_consistency':True,'threads':3,'note':__doc__},indent=2))
 runs=[]
 for seed in args.seeds:
  for mode in ['independent','joint']:
   torch.manual_seed(seed);np.random.seed(seed)
   model=FrozenViewHead(x.shape[-1],g.shape[-1]);couplings=nn.Parameter(torch.zeros(45));parameters=list(model.parameters())+([couplings] if mode=='joint' else [])
   optimizer=torch.optim.AdamW(parameters,lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
   pos=target[tr].sum(0);pw=((len(tr)-pos)/pos.clamp_min(1)).sqrt().clamp(.75,6)
   loader=DataLoader(TensorDataset(x[tr],g[tr],target[tr],codes[tr]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
   begin=time.monotonic()
   for epoch in range(8):
    model.train();losses=[]
    for xb,gb,yb,cb in loader:
     optimizer.zero_grad(set_to_none=True);logits=model(xb,gb)
     if mode=='independent':loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,yb,pos_weight=pw)
     else:
      energy=logits@states.T+logprior+couplings@pair.T
      probs=energy.softmax(1)@states
      # Proper joint likelihood plus metric-compatible marginal BCE; one joint model.
      bce=-(pw*yb*probs.clamp_min(1e-7).log()+(1-yb)*(1-probs).clamp_min(1e-7).log()).mean()
      loss=bce+.1*torch.nn.functional.cross_entropy(energy,cb)
     assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,5);optimizer.step();losses.append(loss.item())
    scheduler.step();print(json.dumps({'mode':mode,'seed':seed,'epoch':epoch+1,'loss':np.mean(losses)}),flush=True)
   model.eval();pred=[]
   with torch.inference_mode():
    for ix in np.array_split(np.r_[cal,screen],25):
     logits=model(x[ix],g[ix]);p=logits.sigmoid() if mode=='independent' else (logits@states.T+logprior+couplings@pair.T).softmax(1)@states
     pred.append(p.numpy())
   p=np.concatenate(pred);a,r,t,_=optimize_quality_blend(y[cal],p[:len(cal)])
   metrics=competition_score(y[screen],enforce_quality_consistency(p[len(cal):],a,r)>=t)
   # Also direct thresholds, to expose whether postprocessing breaks coherence.
   from src.metrics import optimize_thresholds
   dt=optimize_thresholds(y[cal],p[:len(cal)]);direct=competition_score(y[screen],p[len(cal):]>=dt)
   row={'mode':mode,'seed':seed,'metrics':metrics,'direct_metrics':direct,'alpha':a,'rule':r,'seconds':time.monotonic()-begin};runs.append(row);print(json.dumps(row),flush=True)
   np.savez_compressed(out/f'{mode}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],thresholds=t)
   torch.save({'model':model.state_dict(),'couplings':couplings.detach(),'states':states,'logprior':logprior,'geometry_mean':mean,'geometry_std':std,'columns':cleaner.columns},out/f'{mode}_{seed}.pt')
   (out/'results.json').write_text(json.dumps({'runs':runs,'seconds':time.monotonic()-start},indent=2))
if __name__=='__main__':main()
