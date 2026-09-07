"""Fixed CPU gate for train-only quality-negative strata weights; no GPU."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import TensorDataset,DataLoader
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS
from src.single19_quality_strata import quality_strata_weights,apply_quality_weights
from src.single19_dense import align_fixed_ids
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.screen_feature_ideas import masked_geometry

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 torch.set_num_threads(2);root=Path('data/AIC_data');cache=Path('data/siglip2_so400m384')
 manifest=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text());parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']];ids=sum(parts,[]);tr,cal,screen=[np.array(p) for p in align_fixed_ids(ids,parts)]
 labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
 if not (np.all(folds[tr]==2) and np.all(folds[cal]==1) and np.all(folds[screen]==1)):raise ValueError('Wrong original-fold isolation')
 all_ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
 if not all_ids.is_unique:raise ValueError('Duplicate cached IDs')
 positions=pd.Index(all_ids).get_indexer(ids)
 if (positions<0).any():raise ValueError('Missing cached IDs')
 x=np.array(np.load(cache/'train.npy',mmap_mode='r')[positions],dtype=np.float32)
 if x.shape!=(len(ids),6,2304) or not np.isfinite(x).all():raise ValueError('Invalid SigLIP cache')
 frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
 g=frame.fillna(median).to_numpy(np.float32);mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10);selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];g=masked_geometry(g,cleaner.columns,selected)
 train_targets=torch.from_numpy(y[tr]);label_weights=metric_label_weights(train_targets);positive=train_targets.sum(0);pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6)
 weights={f:quality_strata_weights(train_targets,f) for f in [1.,2.]};out.mkdir(parents=True)
 (out/'manifest.json').write_text(json.dumps({'parts':manifest['parts'],'epochs':8,'batch_size':64,'seeds':[42,43],'factors':[1,2],'loss':'metric BCE, unchanged sqrt pos_weight; only training quality-negative rows receive population-normalized strata weights','weight_fit':{str(k):v[1] for k,v in weights.items()},'threads':2,'note':'Hypothesis informed by fold0 hard-error audit; this reused development screen is not pristine holdout. No calibration/evaluation labels enter fitting weights/scalers. Standard calibration only, no additional threshold sweep.'},indent=2))
 runs=[];started=time.monotonic()
 for seed in [42,43]:
  for factor in [1.,2.]:
   torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHead(2304,g.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
   train=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),train_targets,weights[factor][0]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));begin=time.monotonic()
   for epoch in range(8):
    model.train()
    for xb,gb,t,quality_weight in train:
     optimizer.zero_grad(set_to_none=True);elementwise=torch.nn.functional.binary_cross_entropy_with_logits(model(xb,gb),t,pos_weight=pw,reduction='none')
     loss=(apply_quality_weights(elementwise,quality_weight)*label_weights).sum(1).mean()
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
     loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
    scheduler.step()
   model.eval()
   with torch.inference_mode():p=np.concatenate([model(torch.from_numpy(x[ix]),torch.from_numpy(g[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
   alpha,rule,thresholds,_=optimize_quality_blend(y[cal],p[:len(cal)]);metrics=competition_score(y[screen],enforce_quality_consistency(p[len(cal):],alpha,rule)>=thresholds)
   row={'factor':factor,'seed':seed,'metrics':metrics,'quality_ap':float(average_precision_score(y[screen,-1],p[len(cal):,-1])),'seconds':time.monotonic()-begin};runs.append(row);print(json.dumps(row),flush=True)
   np.savez_compressed(out/f'factor{int(factor)}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],thresholds=thresholds,quality_alpha=alpha,quality_rule=rule)
   torch.save({'model':model.state_dict(),'factor':factor,'seed':seed,'weight_fit':weights[factor][1],'geometry_mean':mean,'geometry_std':std,'geometry_median':median.to_numpy(),'geometry_columns':cleaner.columns,'selected':selected,'quality_alpha':alpha,'quality_rule':rule,'thresholds':thresholds},out/f'factor{int(factor)}_{seed}.pt')
   (out/'results.json').write_text(json.dumps({'runs':runs,'seconds':time.monotonic()-started},indent=2))
if __name__=='__main__':main()
