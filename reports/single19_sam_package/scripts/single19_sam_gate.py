"""Immutable CPU compact SAM gate. Preparation never starts training."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend
from src.single19_sam import sam_step


def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path,value):
 path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
 with temporary.open('w') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
 temporary.replace(path)

def validate_split(ids,folds):
 if len(ids)!=3074 or len(set(ids))!=3074:raise ValueError('Exact unique3074 required')
 if len(folds)!=3074 or not np.all(folds[:1553]==2) or not np.all(folds[1553:]==1):raise ValueError('Trainfold2/cal-screenfold1 required')
 return np.arange(1553),np.arange(1553,2053),np.arange(2053,3074)

def artifact_manifest(out,package_sha,names):
 files={}
 for name in names:
  p=out/name
  if Path(name).is_absolute() or '..' in Path(name).parts or not p.is_file():raise ValueError('Missing or unsafe artifact '+name)
  files[name]={'bytes':p.stat().st_size,'sha256':sha(p)}
 record={'complete':True,'package_manifest_sha256':package_sha,'files':files};atomic(out/'artifacts_manifest.json',record);return record

def verify_artifacts(out,record):
 if record.get('complete') is not True:raise ValueError('Incomplete artifacts')
 for name,entry in record['files'].items():
  p=out/name
  if Path(name).is_absolute() or '..' in Path(name).parts or not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:raise ValueError('Artifact mismatch')

def prepare(args):
 import shutil
 from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
 package=Path(args.package)
 if package.exists():raise FileExistsError('Fresh package required')
 paths=['reports/single19_metric_rank_control/manifest.json','data/AIC_data/train.csv','models/folds.csv','data/AIC_data/train_features.csv','data/AIC_data/train_topology.csv','data/AIC_data/train_stat_v1.csv','models_stat_v1/selection.json','data/siglip2_so400m384/train.npy','data/siglip2_so400m384/train_ids.csv']
 sources={str(Path(p).resolve()):sha(p) for p in paths}
 manifest=json.loads(Path(paths[0]).read_text());parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']]
 if list(map(len,parts))!=[1553,500,1021]:raise ValueError('Wrong part sizes')
 ids=sum(parts,[]);folds=pd.read_csv(paths[2]).set_index('item_id').loc[ids,'fold'].to_numpy();tr,cal,screen=validate_split(ids,folds)
 labels=pd.read_csv(paths[1]).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
 g=frame.fillna(median).to_numpy(np.float32);mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10);selected=json.loads(Path(paths[6]).read_text())['columns'];g*=np.array([c in selected for c in cleaner.columns],np.float32)
 if not np.isfinite(g).all():raise ValueError('Nonfinite geometry')
 package.mkdir(parents=True);np.savez_compressed(package/'data.npz',ids=ids,folds=folds,g=g,y=y,geometry_mean=mean,geometry_std=std,geometry_median=median.to_numpy(),geometry_columns=cleaner.columns,selected=selected)
 (package/'src').mkdir();(package/'scripts').mkdir()
 for p in Path('src').glob('*.py'):shutil.copy2(p,package/'src'/p.name)
 shutil.copy2(__file__,package/'scripts'/Path(__file__).name)
 config={'parts':manifest['parts'],'sources':sources,'cache':str(Path('data/siglip2_so400m384').resolve()),'epochs':8,'horizon':8,'batch':64,'seeds':[42,43],'rho':[0.,.05],'lr':5e-4,'weight_decay':.01,'clip':5,'threads':2,'deadline_seconds':900,'device':'cpu','note':'One frozen-SigLIP model with full selected geometry. Reused development screen; no ensemble. No GPU implementation/authorization.'}
 atomic(package/'config.json',config);atomic(package/'manifest.json',{'sha256':{str(p.relative_to(package)):sha(p) for p in sorted(package.rglob('*')) if p.is_file()}})
 print('PREPARED',sha(package/'manifest.json'),flush=True)

def smoke(x,g,y,pw,lw):
 torch.manual_seed(42);source=FrozenViewHead(2304,g.shape[1]);control=copy.deepcopy(source);optimizer=torch.optim.AdamW(source.parameters(),lr=5e-4,weight_decay=.01);other=torch.optim.AdamW(control.parameters(),lr=5e-4,weight_decay=.01)
 def closure(m):return (torch.nn.functional.binary_cross_entropy_with_logits(m(x,g),y,pos_weight=pw,reduction='none')*lw).sum(1).mean()
 for _ in range(2):
  before=torch.random.get_rng_state();optimizer.zero_grad(set_to_none=True);closure(source).backward();torch.nn.utils.clip_grad_norm_(source.parameters(),5);optimizer.step();after=torch.random.get_rng_state();torch.random.set_rng_state(before);sam_step(control,other,lambda:closure(control),0.)
  if not torch.equal(after,torch.random.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(source.parameters(),control.parameters())):raise ValueError('Real head rho0 differs from ordinary AdamW')
 candidate=copy.deepcopy(control);opt=torch.optim.AdamW(candidate.parameters(),lr=5e-4,weight_decay=.01);before=[p.detach().clone() for p in candidate.parameters()];losses=[sam_step(candidate,opt,lambda:closure(candidate),.05) for _ in range(2)]
 if not any(not torch.equal(a,b) for a,b in zip(before,candidate.parameters())):raise RuntimeError('No real gradient update')
 return {'rho0_exact_ordinary_adamw':True,'rng_exact':True,'ordinary_steps':2,'candidate_steps':2,'candidate_losses':losses,'all_finite':all(bool(torch.isfinite(p).all()) for p in candidate.parameters()),'training_rows_only':len(x),'GPU':False}

def run(args):
 package=Path(args.package).resolve();out=Path(args.output);started=time.monotonic()
 if Path(__file__).resolve()!=package/'scripts/single19_sam_gate.py':raise ValueError('Run immutable packaged source')
 config=json.loads((package/'config.json').read_text());manifest=json.loads((package/'manifest.json').read_text());package_sha=sha(package/'manifest.json')
 review=json.loads(Path(args.review).read_text())
 if review.get('status')!='pass' or review.get('package_manifest_sha256')!=package_sha:raise ValueError('Exact independent review required')
 for name,h in manifest['sha256'].items():
  if not (package/name).resolve().is_relative_to(package) or sha(package/name)!=h:raise ValueError('Package drift')
 for name,h in config['sources'].items():
  if sha(name)!=h:raise ValueError('Input source drift '+name)
 if out.exists():raise FileExistsError('Fresh output required')
 out.mkdir(parents=True);atomic(out/'status.json',{'stage':'preflight','pid':os.getpid()})
 def deadline():
  if time.monotonic()-started>900:raise TimeoutError('Fixed15minute budget exceeded; no automatic retry')
 try:
  torch.set_num_threads(2);data=np.load(package/'data.npz',allow_pickle=False);ids=data['ids'].tolist();g=data['g'];y=data['y'];tr,cal,screen=validate_split(ids,data['folds']);cache=Path(config['cache']);all_ids=pd.read_csv(cache/'train_ids.csv').item_id
  if not all_ids.is_unique:raise ValueError('Duplicate cache IDs')
  pos=pd.Index(all_ids).get_indexer(ids)
  if (pos<0).any():raise ValueError('Missing cache IDs')
  x=np.array(np.load(cache/'train.npy',mmap_mode='r')[pos],np.float32)
  if x.shape!=(3074,6,2304) or not np.isfinite(x).all() or g.shape[0]!=3074 or y.shape!=(3074,11):raise ValueError('Wrong input shapes')
  target=torch.from_numpy(y[tr]);positive=target.sum(0);pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(target)
  atomic(out/'provenance.json',{'package_manifest_sha256':package_sha,'config':config,'GPU':False});atomic(out/'smoke.json',smoke(torch.from_numpy(x[:64]),torch.from_numpy(g[:64]),target[:64],pw,lw));deadline();runs=[]
  for seed in [42,43]:
   for arm,rho in [('rho0',0.),('rho005',.05)]:
    torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHead(2304,g.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
    train=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),target),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for epoch in range(8):
     model.train()
     for xb,gb,t in train:
      deadline();sam_step(model,optimizer,lambda:(torch.nn.functional.binary_cross_entropy_with_logits(model(xb,gb),t,pos_weight=pw,reduction='none')*lw).sum(1).mean(),rho)
     scheduler.step();atomic(out/'status.json',{'stage':'training','arm':arm,'seed':seed,'epoch':epoch+1});print('TRAIN',arm,seed,epoch+1,flush=True)
    model.eval()
    with torch.inference_mode():p=np.concatenate([model(torch.from_numpy(x[ix]),torch.from_numpy(g[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
    deadline();alpha,rule,t,_=optimize_quality_blend(y[cal],p[:500]);metrics=competition_score(y[screen],enforce_quality_consistency(p[500:],alpha,rule)>=t);aps={label:float(average_precision_score(y[screen,i],p[500:,i])) for i,label in enumerate(TARGET_COLUMNS)}
    np.savez_compressed(out/f'{arm}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],thresholds=t,quality_alpha=alpha,quality_rule=rule)
    torch.save({'model':model.state_dict(),'seed':seed,'rho':rho,'package_manifest_sha256':package_sha,'geometry_mean':data['geometry_mean'],'geometry_std':data['geometry_std'],'geometry_median':data['geometry_median'],'geometry_columns':data['geometry_columns'],'selected':data['selected'],'quality_alpha':alpha,'quality_rule':rule,'thresholds':t},out/f'{arm}_{seed}.pt')
    runs.append({'arm':arm,'seed':seed,'metrics':metrics,'ap':aps});atomic(out/'results.json',runs)
  lookup={(r['arm'],r['seed']):r for r in runs};delta=[lookup['rho005',s]['metrics']['score']-lookup['rho0',s]['metrics']['score'] for s in [42,43]];apdelta=[lookup['rho005',s]['ap']['OUTPUT:quality']-lookup['rho0',s]['ap']['OUTPUT:quality'] for s in [42,43]];binary={}
  for arm in ['rho0','rho005']:
   for seed in [42,43]:
    d=np.load(out/f'{arm}_{seed}.npz');binary[arm,seed]=enforce_quality_consistency(d['probabilities'][500:],float(d['quality_alpha']),str(d['quality_rule']))>=d['thresholds']
  rng=np.random.default_rng(20260906);values=[]
  for _ in range(1000):
   deadline();ix=rng.integers(0,1021,1021);values.append(np.mean([competition_score(y[screen][ix],binary['rho005',s][ix])['score']-competition_score(y[screen][ix],binary['rho0',s][ix])['score'] for s in [42,43]]))
  atomic(out/'paired_ci.json',{'mean_delta':float(np.mean(delta)),'seed_deltas':delta,'replicates':1000,'fixed_calibration_paired_percentile95':np.quantile(values,[.025,.975]).tolist()});atomic(out/'decision.json',{'advance':bool(np.mean(delta)>=.15 and min(delta)>0 and min(apdelta)>=0),'mean_score_delta':float(np.mean(delta)),'seed_deltas':delta,'quality_ap_deltas':apdelta,'no_rescue_sweep':True})
  names=['provenance.json','smoke.json','results.json','paired_ci.json','decision.json']+[f'{a}_{s}.{ext}' for a in ['rho0','rho005'] for s in [42,43] for ext in ['npz','pt']];record=artifact_manifest(out,package_sha,names);verify_artifacts(out,record);atomic(out/'status.json',{'stage':'complete','exitcode':0,'seconds':time.monotonic()-started})
 except Exception as e:atomic(out/'status.json',{'stage':'failed','error':str(e)});raise

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','run']);ap.add_argument('--package',default='reports/single19_sam_package');ap.add_argument('--output',default='reports/single19_sam_gate');ap.add_argument('--review',default='reports/single19_sam_independent_review.json');args=ap.parse_args();prepare(args) if args.mode=='prepare' else run(args)
if __name__=='__main__':main()
