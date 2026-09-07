"""Matched CPU zero-spatial / dense gate with fixed final epoch and calibration."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,Dataset
from src.single19_dense import SingleDenseHead,align_fixed_ids
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from scripts.screen_feature_ideas import masked_geometry
from sklearn.metrics import average_precision_score

class Rows(Dataset):
 def __init__(self,indices,global_features,geometry,dense,occupancy,targets):
  self.indices=indices;self.global_features=global_features;self.geometry=geometry;self.dense=dense;self.occupancy=occupancy;self.targets=targets
 def __len__(self):return len(self.indices)
 def __getitem__(self,index):
  i=self.indices[index]
  return tuple(torch.from_numpy(np.array(x[i],dtype=np.float32)) for x in [self.global_features,self.geometry,self.dense,self.occupancy,self.targets])

@torch.inference_mode()
def predict(model,loader,zero):
 model.eval();p=[]
 for v,g,d,o,_ in loader:p.append(model(v,g,d,o,zero_spatial=zero).sigmoid().numpy())
 return np.concatenate(p)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cache',default='data/single19_dense_screen');ap.add_argument('--output',required=True);ap.add_argument('--seeds',nargs='+',type=int,default=[42,43]);ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--variants',nargs='+',choices=['zero','dense'],default=['zero','dense']);ap.add_argument('--max-steps',type=int,default=0);ap.add_argument('--batch-size',type=int,default=32);args=ap.parse_args()
 if args.batch_size<1:raise ValueError('Positive batch size required')
 torch.set_num_threads(3);out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 cache=Path(args.cache);meta=json.loads((cache/'complete.json').read_text())
 if not meta['complete_fixed_screen']:raise ValueError('Smoke cache cannot be used for screen')
 manifest=json.loads(Path(meta['manifest']).read_text());ids=pd.read_csv(cache/'ids.csv',dtype={'item_id':str}).item_id.tolist()
 tr,cal,screen=[np.array(p) for p in align_fixed_ids(ids,[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']])]
 root=Path('data/AIC_data');labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
 if not (np.all(folds[tr]==2) and np.all(folds[cal]==1) and np.all(folds[screen]==1)):raise ValueError('Wrong original fold separation')
 global_features=np.load(cache/'global.npy',mmap_mode='r');dense=np.load(cache/'spatial.npy',mmap_mode='r');occupancy=np.load(cache/'occupancy.npy',mmap_mode='r')
 if meta['rows']!=len(ids):raise ValueError('Wrong metadata rows')
 if dense.shape!=(len(ids),6,64,1152) or dense.shape!=tuple(meta['shape']) or occupancy.shape!=dense.shape[:3] or global_features.shape!=(len(ids),6,2304):raise ValueError('Wrong feature shape')
 for start in range(0,len(ids),64):
  if not all(np.isfinite(a[start:start+64]).all() for a in [dense,occupancy,global_features]):raise ValueError('Nonfinite features')
 if not ((occupancy>=0).all() and (occupancy<=1).all()):raise ValueError('Invalid occupancy')
 frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame)
 median=frame.iloc[tr].median().fillna(0);geometry=frame.fillna(median).to_numpy(np.float32);mean=geometry[tr].mean(0);std=geometry[tr].std(0).clip(1e-6);geometry=np.clip((geometry-mean)/std,-10,10)
 selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];geometry=masked_geometry(geometry,cleaner.columns,selected)
 out.mkdir(parents=True);(out/'manifest.json').write_text(json.dumps({'arguments':vars(args),'parts':manifest['parts'],'cache':str(cache),'note':'One jointly learned global+spatial head; fixed final epoch; no fold0; train-only preprocessing; thresholds/quality rule on calibration only; historical screen reuse is not pristine holdout.'},indent=2))
 positive=y[tr].sum(0);pw=torch.from_numpy(np.sqrt((len(tr)-positive)/np.maximum(positive,1)).clip(.75,6));runs=[];started=time.monotonic()
 for seed in args.seeds:
  for variant in args.variants:
   torch.manual_seed(seed);np.random.seed(seed);zero=variant=='zero';model=SingleDenseHead(2304,geometry.shape[-1],dense.shape[-1])
   optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
   def load(indices,shuffle=False):return DataLoader(Rows(indices,global_features,geometry,dense,occupancy,y),batch_size=args.batch_size,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(seed))
   train=load(tr,True);valid=load(np.r_[cal,screen]);begin=time.monotonic();history=[]
   for epoch in range(args.epochs):
    model.train();losses=[];ep=time.monotonic()
    for step,(v,g,d,o,t) in enumerate(train):
     if args.max_steps and step>=args.max_steps:break
     optimizer.zero_grad(set_to_none=True);logits=model(v,g,d,o,zero_spatial=zero);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,t,pos_weight=pw)
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
     loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
    scheduler.step();record={'variant':variant,'seed':seed,'epoch':epoch+1,'loss':float(np.mean(losses)),'seconds':time.monotonic()-ep};history.append(record);print(json.dumps(record),flush=True)
   p=predict(model,valid,zero);a,r,t,_=optimize_quality_blend(y[cal],p[:len(cal)]);pred=enforce_quality_consistency(p[len(cal):],a,r)>=t
   row={'variant':variant,'seed':seed,'metrics':competition_score(y[screen],pred),'quality_ap':float(average_precision_score(y[screen,-1],p[len(cal):,-1])),'seconds':time.monotonic()-begin,'alpha':a,'rule':r,'history':history,'smoke_only':bool(args.max_steps)};runs.append(row)
   np.savez_compressed(out/f'{variant}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],thresholds=t,ids=np.array(ids)[np.r_[cal,screen]])
   torch.save({'model':model.state_dict(),'seed':seed,'epoch':args.epochs,'zero_spatial':zero,'geometry_mean':mean,'geometry_std':std,'geometry_median':median.to_numpy(),'geometry_columns':cleaner.columns,'selected':selected,'quality_alpha':a,'quality_rule':r,'thresholds':t,'cache':str(cache),'metrics':row['metrics']},out/f'{variant}_{seed}.pt')
   (out/'results.json').write_text(json.dumps({'runs':runs,'seconds':time.monotonic()-started},indent=2));print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
if __name__=='__main__':main()
