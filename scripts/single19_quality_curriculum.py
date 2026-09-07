"""One predeclared CPU feature-robustness screen; no hyperparameter rescue."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));os.chdir(Path(__file__).resolve().parents[1])
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.single19_quality_curriculum import curriculum_weights
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 torch.set_num_threads(2);started=time.monotonic();out=Path('reports/single19_quality_curriculum');assert not out.exists();pkg=Path('reports/single19_sam_package');m=json.loads((pkg/'manifest.json').read_text());assert all(sha(pkg/n)==h for n,h in m['sha256'].items());cfg=json.loads((pkg/'config.json').read_text());assert all(sha(n)==h for n,h in cfg['sources'].items());d=np.load(pkg/'data.npz');ids=d['ids'].tolist();g=d['g'];y=d['y'];manifest=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text());assert ids==sum([manifest['parts'][k]['ids'] for k in ['train','calibration','screen']],[])
 tr=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);assert np.all(d['folds'][tr]==2) and np.all(d['folds'][cal]==1) and np.all(d['folds'][screen]==1)
 cache=Path(cfg['cache']);all_ids=pd.read_csv(cache/'train_ids.csv').item_id;assert all_ids.is_unique;pos=pd.Index(all_ids).get_indexer(ids);assert min(pos)>=0;x=np.array(np.load(cache/'train.npy',mmap_mode='r')[pos],np.float32);assert x.shape==(3074,6,2304) and np.isfinite(x).all()
 # Every channel's perturbation units fitted only on train objects/views.
 scale=torch.from_numpy(x[tr].std(axis=(0,1)).clip(1e-6));target=torch.from_numpy(y[tr]);positive=target.sum(0);pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(target)
 out.mkdir();protocol={'method':'one-shot delayed quality FP/FN mining; only train; separate positive/negative weight budgets preserved','mining_epoch':2,'hard_error_fraction':.25,'raw_factor':2,'arms':['zero','curriculum'],'seeds':[42,43],'epochs':8,'batch':64,'lr':5e-4,'train':1553,'calibration':500,'screen':1021,'package_manifest_sha256':sha(pkg/'manifest.json'),'source_sha256':{n:sha(n) for n in ['scripts/single19_quality_curriculum.py','src/single19_quality_curriculum.py','src/frozen_view_head.py','src/metrics.py']},'advance':'mean score delta>=.15, both seeds positive and quality AP nondeclining both','selection':'No factor/quantile/seed sweep; final epoch only; same architecture/init/order. Botharms mine train afterepoch2; controlweights1. Reused development screen.'};(out/'protocol.json').write_text(json.dumps(protocol,indent=2));np.save(out/'train_feature_std.npy',scale.numpy());rows=[];binaries={}
 for seed in [42,43]:
  for arm,enabled in [('zero',False),('curriculum',True)]:
   torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHead(2304,g.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8);loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(g[tr]),target,torch.arange(len(tr))),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
   initsha=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest();history=[];quality_weight=torch.ones(len(tr));mining=None
   for epoch in range(8):
    model.train();losses=[]
    for xb,gb,t,ix in loader:
     if time.monotonic()-started>900:raise TimeoutError('900second CPU screen deadline')
     opt.zero_grad(set_to_none=True);element=torch.nn.functional.binary_cross_entropy_with_logits(model(xb,gb),t,pos_weight=pw,reduction='none');value=(element[:,:-1]*lw[:-1]).sum(1).mean()+lw[-1]*(element[:,-1]*quality_weight[ix]).mean();assert torch.isfinite(value);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(float(value.detach()))
    scheduler.step();history.append(float(np.mean(losses)))
    if epoch==1:
     model.eval()
     with torch.inference_mode():train_p=np.concatenate([model(torch.from_numpy(x[ix]),torch.from_numpy(g[ix])).sigmoid().numpy()[:,-1] for ix in np.array_split(tr,25)])
     weights,mining=curriculum_weights(train_p,y[tr,-1],enabled);quality_weight=torch.from_numpy(weights);mining['train_probability_sha256']=hashlib.sha256(train_p.tobytes()).hexdigest();np.savez_compressed(out/f'{arm}_{seed}_mining.npz',ids=np.asarray(ids)[tr],probabilities=train_p,labels=y[tr,-1],weights=weights)
   model.eval()
   with torch.inference_mode():p=np.concatenate([model(torch.from_numpy(x[ix]),torch.from_numpy(g[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
   alpha,rule,t,_=optimize_quality_blend(y[cal],p[:500]);binary=enforce_quality_consistency(p[500:],alpha,rule)>=t;binaries[arm,seed]=binary;metrics=competition_score(y[screen],binary);aps={k:float(average_precision_score(y[screen,i],p[500:,i])) for i,k in enumerate(TARGET_COLUMNS)}
   np.savez_compressed(out/f'{arm}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.asarray(ids)[np.r_[cal,screen]],alpha=alpha,rule=rule,thresholds=t)
   torch.save({'model':model.state_dict(),'curriculum_enabled':enabled,'quality_train_weights':quality_weight,'seed':seed,'feature_std':scale,'geometry_mean':d['geometry_mean'],'geometry_std':d['geometry_std'],'geometry_median':d['geometry_median'],'geometry_columns':d['geometry_columns'],'selected':d['selected'],'alpha':alpha,'rule':rule,'thresholds':t},out/f'{arm}_{seed}.pt')
   row={'arm':arm,'seed':seed,'initial_sha256':initsha,'metrics':metrics,'ap':aps,'train_loss':history,'mining':mining};rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2));print(json.dumps({k:v for k,v in row.items() if k not in ['ap','train_loss']}),flush=True)
 lookup={(r['arm'],r['seed']):r for r in rows}
 for s in [42,43]:
  assert lookup['zero',s]['initial_sha256']==lookup['curriculum',s]['initial_sha256']
  assert lookup['zero',s]['mining']['train_probability_sha256']==lookup['curriculum',s]['mining']['train_probability_sha256']
 delta=[lookup['curriculum',s]['metrics']['score']-lookup['zero',s]['metrics']['score'] for s in [42,43]];apdelta=[lookup['curriculum',s]['ap']['OUTPUT:quality']-lookup['zero',s]['ap']['OUTPUT:quality'] for s in [42,43]];rng=np.random.default_rng(20260906);values=[]
 for _ in range(1000):
  ix=rng.integers(0,1021,1021);values.append(np.mean([competition_score(y[screen][ix],binaries['curriculum',s][ix])['score']-competition_score(y[screen][ix],binaries['zero',s][ix])['score'] for s in [42,43]]))
 result={'mean_delta':float(np.mean(delta)),'seed_deltas':delta,'quality_ap_deltas':apdelta,'ci95':np.quantile(values,[.025,.975]).tolist(),'advance':bool(np.mean(delta)>=.15 and min(delta)>0 and min(apdelta)>=0),'seconds':time.monotonic()-started};(out/'decision.json').write_text(json.dumps(result,indent=2));(out/'artifacts_manifest.json').write_text(json.dumps({'sha256':{str(p.relative_to(out)):sha(p) for p in out.iterdir()}},indent=2))
 for p in out.iterdir():p.chmod(0o444)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
