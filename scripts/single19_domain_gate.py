"""CPU paired original224/adapted224 frozen-head gate; fixed8epochs seeds42/43."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score
from src.single19_domain import BACKBONE,REVISION
from src.single19_dense import align_fixed_ids
from src.frozen_view_head import FrozenViewHead
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.screen_feature_ideas import masked_geometry

def read_cache(path):
 path=Path(path);cfg=json.loads((path/'config.json').read_text());meta=json.loads((path/'train_complete.json').read_text());ids=pd.read_csv(path/'train_ids.csv',dtype={'item_id':str}).item_id.tolist()
 if not cfg['complete_fixed_screen'] or cfg['backbone']!=BACKBONE or cfg['revision']!=REVISION or cfg['size']!=224:raise ValueError('Require exact full DINO-B224 cache')
 parts=[cfg['manifest']['parts'][p]['ids'] for p in ['train','calibration','screen']];indices=align_fixed_ids(ids,parts)
 raw=np.load(path/'train.npy',mmap_mode='r')
 if meta['rows']!=len(ids) or raw.shape!=(len(ids),6,1536) or list(raw.shape)!=meta['shape'] or raw.dtype!=np.float16 or not np.isfinite(raw).all():raise ValueError('Invalid descriptor cache')
 return cfg,ids,indices,np.array(raw,dtype=np.float32)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--original',required=True);ap.add_argument('--adapted',required=True);ap.add_argument('--supervised');ap.add_argument('--output',required=True);args=ap.parse_args()
 out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 torch.set_num_threads(3);caches={name:read_cache(path) for name,path in [('original',args.original),('adapted',args.adapted)]+([('supervised',args.supervised)] if args.supervised else [])}
 cfg,ids,parts,_=caches['original'];tr,cal,screen=[np.array(p) for p in parts]
 if cfg['adaptation_metadata'] is not None:raise ValueError('Original control must be unadapted')
 for name,(other,keys,indices,_) in caches.items():
  if keys!=ids or indices!=parts:raise ValueError('Cache ID order/split mismatch')
  for k in ['mean','std','encoder_weight_dtype','activation_dtype','cache_dtype']:
   if cfg[k]!=other[k]:raise ValueError('Unmatched extraction precision/normalization')
  if name!='original':
   a=other['adaptation_metadata'];expected='masked' if name=='adapted' else 'supervised'
   if not a or a['smoke_only'] or not a['trained'] or a['arguments']['variant']!=expected or not set(a['adaptation_ids']).issubset(np.array(ids)[tr]) or len(set(a['adaptation_ids']))!=512:raise ValueError('Invalid/contaminated adaptation metadata')
 if 'supervised' in caches:
  a=caches['adapted'][0]['adaptation_metadata'];b=caches['supervised'][0]['adaptation_metadata']
  if a['adaptation_ids']!=b['adaptation_ids'] or a['completed_steps']!=b['completed_steps']:raise ValueError('Unmatched adaptation data/update budget')
  for key in ['batch_size','early_blocks','seed']:
   if a['arguments'][key]!=b['arguments'][key]:raise ValueError('Unmatched supervised adaptation control')
 root=Path('data/AIC_data');labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
 if not (np.all(folds[tr]==2) and np.all(folds[cal]==1) and np.all(folds[screen]==1)):raise ValueError('Wrong original fold isolation')
 frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0);g=frame.fillna(median).to_numpy(np.float32)
 mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10);selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];g=masked_geometry(g,cleaner.columns,selected)
 out.mkdir(parents=True);(out/'manifest.json').write_text(json.dumps({'arguments':vars(args),'source_manifest':cfg['manifest'],'epochs':8,'seeds':[42,43],'note':'Only encoder representation differs. Fresh identical FrozenViewHeads; train-only scaler, calibration-only thresholds, fixed final epoch.512train-only adaptation subset; downstream all original fixed learning rows. No336-vs224 comparison.'},indent=2))
 positive=y[tr].sum(0);pw=torch.from_numpy(np.sqrt((len(tr)-positive)/np.maximum(positive,1)).clip(.75,6));runs=[]
 for seed in [42,43]:
  for name,(_,_,_,x) in caches.items():
   torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHead(1536,g.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
   loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),torch.from_numpy(y[tr])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));start=time.monotonic()
   for epoch in range(8):
    model.train()
    for xb,gb,yb in loader:
     optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.binary_cross_entropy_with_logits(model(xb,gb),yb,pos_weight=pw)
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite head loss')
     loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
    scheduler.step()
   model.eval()
   with torch.inference_mode():p=np.concatenate([model(torch.from_numpy(x[ix]),torch.from_numpy(g[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
   a,r,t,_=optimize_quality_blend(y[cal],p[:len(cal)]);metrics=competition_score(y[screen],enforce_quality_consistency(p[len(cal):],a,r)>=t)
   row={'variant':name,'seed':seed,'metrics':metrics,'quality_ap':float(average_precision_score(y[screen,-1],p[len(cal):,-1])),'seconds':time.monotonic()-start};runs.append(row);print(json.dumps(row),flush=True)
   np.savez_compressed(out/f'{name}_{seed}.npz',probabilities=p,thresholds=t,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],quality_alpha=a,quality_rule=r)
   torch.save({'model':model.state_dict(),'variant':name,'seed':seed,'geometry_mean':mean,'geometry_std':std,'geometry_median':median.to_numpy(),'geometry_columns':cleaner.columns,'selected':selected,'quality_alpha':a,'quality_rule':r,'thresholds':t},out/f'{name}_{seed}.pt')
   (out/'results.json').write_text(json.dumps({'runs':runs},indent=2))
if __name__=='__main__':main()
