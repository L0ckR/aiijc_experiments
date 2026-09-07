"""CPU paired conditional map-localization quality probe."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='3'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,copy,hashlib,json,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score,enforce_quality_consistency,optimize_quality_blend

ARMS=('zero','shuffled','aligned'); AUX=[3,4,9] # lowpoly,noisy,simple
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class MapNet(torch.nn.Module):
 def __init__(self):
  super().__init__();self.cnn=torch.nn.Sequential(torch.nn.Conv2d(2,8,3,padding=1),torch.nn.GELU(),torch.nn.Conv2d(8,8,3,padding=1),torch.nn.GELU());self.film=torch.nn.Linear(1536,16);self.aux=torch.nn.Linear(48,3);self.res=torch.nn.Linear(48,1);torch.nn.init.zeros_(self.res.weight);torch.nn.init.zeros_(self.res.bias)
 def forward(self,maps,globalv):
  n=maps.shape[0];x=self.cnn(maps.reshape(n*6,2,24,24));s,b=self.film(globalv.reshape(n*6,-1)).chunk(2,-1);x=x*(1+s[:,:,None,None])+b[:,:,None,None];z=x.mean((2,3)).reshape(n,48);return self.res(z),self.aux(z)
def pred(head,mapnet,v,g,m):
 head.eval();mapnet.eval();out=[]
 with torch.inference_mode():
  for q in np.array_split(np.arange(len(v)),32):out.append((head(v[q],g[q])+mapnet(m[q],v[q])[0]).sigmoid().numpy()[:,0])
 return np.concatenate(out)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);models=Path(c['models'])
 if (out/'results.json').exists():raise FileExistsError('fresh output required')
 torch.set_num_threads(3);torch.set_num_interop_threads(1);st=time.monotonic();models.mkdir(parents=True,exist_ok=True);log=(out/'train.log').open('a')
 def rec(e,**kw):log.write(json.dumps({'event':e,'seconds':time.monotonic()-st,**kw})+'\n');log.flush()
 man=json.loads(Path(c['manifest']).read_text());ids=np.asarray(sum([man['parts'][p]['ids'] for p in ['train','calibration','screen']],[]),str);d=np.load(c['package'],allow_pickle=False)
 if not np.array_equal(d['ids'].astype(str),ids):raise ValueError('package order')
 y=np.asarray(d['y'],np.float32);g=np.asarray(d['g'],np.float32);z=np.load(c['maps'],allow_pickle=False)
 if not np.array_equal(z['ids'].astype(str),ids) or z['distances'].shape!=(3074,6,24,24) or z['occupancy'].shape!=(3074,6,24,24):raise ValueError('map schema')
 cacheids=pd.read_csv(Path(c['cache'])/'train_ids.csv',dtype={'item_id':str}).item_id;pos=pd.Index(cacheids).get_indexer(ids);v=np.asarray(np.load(Path(c['cache'])/'train.npy',mmap_mode='r')[pos],np.float32)
 valid=(z['occupancy']>=c['foreground_threshold']).astype(np.float32);aligned=np.stack([z['distances']*valid,z['occupancy']],2).astype(np.float32);shuf=aligned.copy()
 for i,item in enumerate(ids):
  seed=int.from_bytes(hashlib.sha256(item.encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
  for j in range(6):
   q=np.flatnonzero(valid[i,j].ravel()>0);shuf[i,j,0].ravel()[q]=aligned[i,j,0].ravel()[q][rng.permutation(len(q))]
 maps={'zero':np.zeros_like(aligned),'shuffled':shuf,'aligned':aligned};tr=np.arange(1553);cal=np.arange(1553,2053);sc=np.arange(2053,3074);tv,tg,ty=torch.from_numpy(v),torch.from_numpy(g),torch.from_numpy(y);tm={k:torch.from_numpy(x) for k,x in maps.items()};qpw=((len(tr)-ty[tr,10:].sum(0))/ty[tr,10:].sum(0).clamp_min(1)).sqrt();apw=((len(tr)-ty[tr][:,AUX].sum(0))/ty[tr][:,AUX].sum(0).clamp_min(1)).sqrt()
 prob={};binary={};runs=[];calibs={}
 for seed in c['seeds']:
  torch.manual_seed(seed);np.random.seed(seed);base=FrozenViewHead(1536,g.shape[1],targets=1);branch=MapNet();pairs={k:(copy.deepcopy(base),copy.deepcopy(branch)) for k in ARMS};opts={k:torch.optim.AdamW(list(h.parameters())+list(m.parameters()),lr=c['learning_rate'],weight_decay=c['weight_decay']) for k,(h,m) in pairs.items()};sch={k:torch.optim.lr_scheduler.CosineAnnealingLR(o,c['epochs']) for k,o in opts.items()}
  for epoch in range(c['epochs']):
   order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*100+epoch))
   for start in range(0,len(order),c['batch_size']):
    ix=tr[order[start:start+c['batch_size']].numpy()];before=torch.random.get_rng_state();after=None
    for arm in ARMS:
     torch.random.set_rng_state(before);h,m=pairs[arm];o=opts[arm];o.zero_grad(set_to_none=True);ql,al=m(tm[arm][ix],tv[ix]);loss=.5*torch.nn.functional.binary_cross_entropy_with_logits(h(tv[ix],tg[ix])+ql,ty[ix,10:],pos_weight=qpw)+.1*torch.nn.functional.binary_cross_entropy_with_logits(al,ty[ix][:,AUX],pos_weight=apw);loss.backward();torch.nn.utils.clip_grad_norm_(list(h.parameters())+list(m.parameters()),5);o.step();after=torch.random.get_rng_state() if after is None else after
    torch.random.set_rng_state(after)
   for arm in ARMS:sch[arm].step()
  for arm,(h,m) in pairs.items():
   q=pred(h,m,tv[np.r_[cal,sc]],tg[np.r_[cal,sc]],tm[arm][np.r_[cal,sc]]); old=np.load(Path(c['prior_output'])/f'global_reference_s{seed}_screen.npz',allow_pickle=False)
   if not np.array_equal(old['ids'].astype(str),ids[np.r_[cal,sc]]):raise ValueError('prior ids')
   p=np.column_stack([old['probabilities'][:,:10],q]);alpha,rule,th,cm=optimize_quality_blend(y[cal],p[:500]);b=(enforce_quality_consistency(p[500:],alpha,rule)>=th).astype(np.int8);key=f'{arm}_s{seed}';prob[key]=p;binary[key]=b;calibs[key]={'alpha':alpha,'rule':rule,'thresholds':th.tolist(),'calibration_metrics':cm};runs.append({'arm':arm,'seed':seed,'metrics':competition_score(y[sc],b),'quality_ap':float(average_precision_score(y[sc,10],p[500:,10]))});np.savez_compressed(out/f'{key}.npz',ids=ids[np.r_[cal,sc]],probabilities=p,binary_predictions=b,labels=y[np.r_[cal,sc]]);torch.save({'head':h.state_dict(),'mapnet':m.state_dict(),'seed':seed,'arm':arm},models/f'{key}.pt')
 changes=[];comp={};rng=np.random.default_rng(2026)
 for cand,basearm in [('aligned','shuffled'),('aligned','zero')]:
  delta=[];boot=[]
  for seed in c['seeds']:
   old,new=binary[f'{basearm}_s{seed}'][:,10],binary[f'{cand}_s{seed}'][:,10];truth=y[sc,10].astype(int);delta.append(10*(f1_score(truth,new)-f1_score(truth,old)))
   for item,t,o,n in zip(ids[sc],truth,old,new):
    if o!=n:changes.append({'comparison':f'{cand}_vs_{basearm}','seed':seed,'item_id':item,'quality':int(t),'baseline_prediction':int(o),'candidate_prediction':int(n),'status':'corrected' if n==t else 'introduced' if o==t else 'swapped_error'})
  for _ in range(1000):
   ix=rng.integers(0,len(sc),len(sc));boot.append(float(np.mean([10*(f1_score(y[sc][ix,10],binary[f'{cand}_s{s}'][ix,10])-f1_score(y[sc][ix,10],binary[f'{basearm}_s{s}'][ix,10])) for s in c['seeds']])))
  comp[f'{cand}_vs_{basearm}']={'quality_f1_times10_seed_deltas':delta,'quality_f1_times10_mean_delta':float(np.mean(delta)),'paired_bootstrap95':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_replicates':1000,'bootstrap_seed':2026}
 pd.DataFrame(changes).to_csv(out/'quality_error_changes.csv',index=False);result={'status':'completed','created_at':datetime.now(timezone.utc).isoformat(),'runs':runs,'calibrations':calibs,'comparisons':comp,'checks':{'map_shape':[3074,6,24,24],'ids_exact':True,'common_prior_defects':True,'defect_thresholds_identical':all(np.array_equal(np.asarray(calibs[f'zero_s{s}']['thresholds'])[:10],np.asarray(calibs[f'aligned_s{s}']['thresholds'])[:10]) for s in c['seeds']),'gpu':False},'protocol':{'arms':{'zero':'zero distance and occupancy maps','shuffled':'ID-deterministic foreground distance shuffle, occupancy retained','aligned':'aligned distance and occupancy'},'auxiliary':'CNN auxiliary BCE lowpoly/noisy/simple total weight .1 every arm','quality':'FrozenViewHead plus zero-initialized map residual; quality BCE .5 sqrt pos weight','reference_bank_caveat':'223 labelled good independent fold2 reference support; disjoint from 3074 queries'},'source_sha256':{str(x):sha(x) for x in [Path(a.config),Path(c['maps']),Path(c['package']),Path(c['manifest']),Path(c['cache'])/'train.npy',Path(c['cache'])/'train_ids.csv',Path(c['prior_output'])/'screen_results.json',Path(__file__),Path('src/frozen_view_head.py'),Path('src/metrics.py')]},'cpu_threads':3,'gpu':False,'seconds':time.monotonic()-st,'note':'Map localization diagnostic on reused screen; no gain/LB claim.'};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');log.close();print(json.dumps(comp),flush=True)
if __name__=='__main__':main()
