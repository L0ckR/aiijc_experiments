"""Prepared-only until explicit lease-backed run. Local pinned OpenShape, no downloads."""
import argparse,hashlib,json,os,sys,time,gc,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset,DataLoader,TensorDataset
from src.single19_openshape_gate import item_seed,raw_geometry,sample_item,encode_items,QualityHead,Standalone
from src.single19_openshape_cache import verify_cache
from src.config import TARGET_COLUMNS
from src.frozen_view_head import metric_label_weights
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.train import seed_everything
WEIGHT_SHA='b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb'
REVISION='5725ec8eae321c84d8f6470faf37b3a3c40b7564'
SUPPORT_REVISION='70dbc29fa30520cb78b4982de671f90600c08685'

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def split(ids,folds):
 if len(ids)!=3074 or len(set(ids))!=3074 or len(folds)!=3074:raise ValueError('Wrong unique IDs')
 if not np.all(np.asarray(folds)[:1553]==2) or not np.all(np.asarray(folds)[1553:]==1):raise ValueError('Fold contamination')
 return np.arange(1553),np.arange(1553,2053),np.arange(2053,3074)

def prepare(args):
 from src.paths import build_file_index,resolve_split_dir
 import shutil
 package=Path(args.package)
 if package.exists():raise FileExistsError('Fresh package required')
 manifest=json.loads(Path(args.manifest).read_text());parts=[manifest['parts'][k]['ids'] for k in ['train','calibration','screen']]
 if list(map(len,parts))!=[1553,500,1021]:raise ValueError('Wrong part counts')
 ids=sum(parts,[]);labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy();tr,_,_=split(ids,folds)
 index=build_file_index(resolve_split_dir(Path(args.data),'train'),'.npz');raw=[];hashes={}
 for n,item in enumerate(ids):
  hashes[item]=sha(index[item])
  with np.load(index[item],allow_pickle=False) as mesh:raw.append(raw_geometry(mesh['vertices']))
  if (n+1)%250==0:print('PREPARED_NPZ',n+1,len(ids),flush=True)
 raw=np.stack(raw)
 if not np.isfinite(raw).all():raise ValueError('Raw geometry overflows float32')
 mean=raw[tr].mean(0);std=raw[tr].std(0).clip(1e-6);g=np.clip((raw-mean)/std,-10,10)
 support=Path(args.support)
 weight=Path(args.weights)
 if sha(weight)!=WEIGHT_SHA:raise ValueError('Pinned weight SHA mismatch')
 package.mkdir(parents=True)
 np.savez_compressed(package/'data.npz',ids=np.array(ids),folds=folds,y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32),g=g,raw_geometry=raw,geometry_mean=mean,geometry_std=std)
 for folder in ['src','scripts']:
  (package/folder).mkdir()
  for p in Path(folder).glob('*.py'):
   if folder=='src' or p.name in ['single19_openshape_compact.py','train.py']:shutil.copy2(p,package/folder/p.name)
 (package/'support/openshape').mkdir(parents=True)
 for p in (support/'openshape').glob('*.py'):shutil.copy2(p,package/'support/openshape'/p.name)
 shutil.copy2(support/'README.md',package/'support/README.md')
 config={'parts':dict(zip(['train','calibration','screen'],parts)),'npz_sha256':hashes,'model':'OpenShape/openshape-pointbert-no-lvis','revision':REVISION,'weight_sha256':WEIGHT_SHA,'support_revision':SUPPORT_REVISION,'support_modified_files':['openshape/pointnet_util.py'],'sampling':'10000 area-uniform with stable item seed; torch FPS RNG fork per item','rgb':[.4]*3,'raw_geometry':'vertex centroidXYZ and extentXYZ; scaler fit1553train only','seeds':[42,43],'warm_epochs':8,'fine_epochs':3,'scheduler_horizon':3,'batch':2,'accumulation':8,'workers':2,'memory_cap_gib':5,'required_free_gib':6,'bn_running_stats_frozen_both_arms':True,'full_after_smoke':True,'advance_mean_delta':.30,'absolute_screen_floor':13.47,'note':'Reused development split, standalone3D; no images/ensemble. Surface points lose mesh connectivity.'}
 (package/'config.json').write_text(json.dumps(config,indent=2));files={str(p.relative_to(package)):sha(p) for p in package.rglob('*') if p.is_file()};(package/'manifest.json').write_text(json.dumps({'sha256':files},indent=2));print('PREPARED',package,flush=True)

class Points(Dataset):
 def __init__(self,ids,g,y,points,rows):self.ids=ids;self.g=g;self.y=y;self.points=points;self.rows=rows
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  item=self.ids[i]
  x=np.array(self.points[self.rows[i]],copy=True)
  return torch.from_numpy(x),torch.from_numpy(self.g[i]),torch.from_numpy(self.y[i]),item_seed(item)

def fingerprint_buffers(model):return {n:v.detach().cpu().clone() for n,v in model.encoder.named_buffers()}

def train(model,loader,pw,lw,epochs,smoke=False):
 parameters=[{'params':model.head.parameters(),'lr':5e-5}]
 if model.train_encoder:parameters.insert(0,{'params':model.encoder.parameters(),'lr':1e-5})
 opt=torch.optim.AdamW(parameters,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3);scaler=torch.amp.GradScaler('cuda',init_scale=1024);buffers=fingerprint_buffers(model)
 selected={}
 if smoke:
  selected={n:p.detach().cpu().clone() for n,p in model.encoder.named_parameters() if n in ['ppat.sa.mlp_convs.0.weight','ppat.transformer.layers.0.0.fn.to_qkv.weight','ppat.transformer.layers.11.0.fn.to_qkv.weight','proj.weight']}
  if len(selected)!=4:raise ValueError('Missing required smoke tensors')
 losses=[]
 for epoch in range(epochs):
  model.train();opt.zero_grad(set_to_none=True);steps=min(2,len(loader)) if smoke else len(loader);running=0.;start=time.monotonic()
  for step,(x,g,y,seeds) in enumerate(loader):
   if step>=steps:break
   loss=(torch.nn.functional.binary_cross_entropy_with_logits(model(x.cuda(),g.cuda(),seeds),y.cuda(),pos_weight=pw,reduction='none')*lw).sum(1).mean()
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite train loss')
   running+=float(loss.detach());window=min(8,steps-step//8*8);scaler.scale(loss/window).backward()
   if (step+1)%8==0 or step+1==steps:
    scaler.unscale_(opt)
    if smoke:
     for n,p in model.encoder.named_parameters():
      if n in selected and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0):raise RuntimeError('Invalid smoke gradient '+n)
    torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
   if (step+1)%50==0 or step+1==steps:print('TRAIN',epoch+1,step+1,steps,running/(step+1),time.monotonic()-start,flush=True)
  scheduler.step();losses.append(running/steps)
 for n,v in model.encoder.named_buffers():
  if not torch.equal(v.detach().cpu(),buffers[n]):raise RuntimeError('BN running buffer changed '+n)
 updates={n:float((dict(model.encoder.named_parameters())[n].detach().cpu()-v).abs().max()) for n,v in selected.items()}
 if smoke and min(updates.values())<=0:raise RuntimeError('Smoke did not update every required encoder tensor')
 return {'losses':losses,'updates':updates,'bn_buffers_unchanged':True,'peak_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.max_memory_reserved(),'epochs':epochs,'scheduler_horizon':3}

def run(args):
 package=Path(args.package).resolve();config=json.loads((package/'config.json').read_text());manifest=json.loads((package/'manifest.json').read_text())
 if Path(__file__).resolve()!=package/'scripts/single19_openshape_compact.py':raise ValueError('Run immutable packaged script')
 for name,h in manifest['sha256'].items():
  p=package/name
  if not p.resolve().is_relative_to(package) or sha(p)!=h:raise ValueError('Package source mismatch')
 if sha(args.weights)!=WEIGHT_SHA:raise ValueError('Exact local checkpoint required; no download')
 lease_fd=int(os.environ.get('SINGLE19_OPENSHAPE_LEASE_FD','-1'))
 if lease_fd<0:raise RuntimeError('Use reviewed shared-lease launcher')
 os.fstat(lease_fd)
 if not args.points_cache:raise ValueError('Verified prepared point cache required')
 data=np.load(package/'data.npz',allow_pickle=False);ids=data['ids'].tolist();g=data['g'];y=data['y'];tr,cal,screen=split(ids,data['folds'])
 if g.shape!=(3074,6) or y.shape!=(3074,11) or not np.isfinite(g).all() or not np.isfinite(y).all():raise ValueError('Invalid prepared features/targets')
 if ids!=sum([config['parts'][p] for p in ['train','calibration','screen']],[]):raise ValueError('Ordered split mismatch')
 if sha(Path(args.points_cache)/'complete.json')!=config['point_cache_manifest_sha256']:raise ValueError('Pinned cache manifest mismatch')
 points,point_record=verify_cache(args.points_cache,ids,config['npz_sha256'],sha(package/'src/single19_openshape_gate.py'))
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
 out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 out.mkdir(parents=True);(out/'claim').write_text(str(os.getpid()))
 sys.path.insert(0,str(package/'support'));import openshape
 # Lock the reviewed ordinary Torch FPS branch; do not select backend by installed DGL.
 import openshape.pointnet_util as pnu;pnu.dgl=None
 def encoder():return openshape.G14(torch.load(args.weights,map_location='cpu',weights_only=True))
 def loader(ix,seed=42,shuffle=False,batch=2):return DataLoader(Points([ids[i] for i in ix],g[ix],y[ix],points,ix),batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),num_workers=2,persistent_workers=True)
 def status(stage,**kw):
  r={'stage':stage,'time':time.time(),**kw};(out/'status.json').write_text(json.dumps(r));print(json.dumps(r),flush=True)
 target=torch.from_numpy(y[tr]);pos=target.sum(0);pw=((len(tr)-pos)/pos.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(target)
 (out/'provenance.json').write_text(json.dumps({'config':config,'package_manifest_sha256':sha(package/'manifest.json'),'source_sha256':sha(__file__),'weight_sha256':WEIGHT_SHA,'npz_count':len(ids),'point_cache_manifest_sha256':config['point_cache_manifest_sha256'],'point_cache_content_key':point_record['content_key']},indent=2))
 try:
  seed_everything(42);status('smoke');model=Standalone(encoder(),QualityHead(),True).cuda();torch.cuda.reset_peak_memory_stats();smoke=train(model,loader(tr[:4]),pw.cuda(),lw.cuda(),1,True)
  if smoke['peak_bytes']>5*2**30:raise RuntimeError('Smoke exceeded cap')
  (out/'smoke.json').write_text(json.dumps(smoke,indent=2));del model;gc.collect();torch.cuda.empty_cache()
  if torch.cuda.mem_get_info()[0]<6*2**30:raise RuntimeError('Insufficient post-smoke free memory; no full run')
  status('extracting_fresh_warmup_features');enc=encoder().cuda().eval();features=np.empty((len(ids),1280),np.float32)
  position=0
  with torch.inference_mode():
   for x,_,_,seeds in loader(np.arange(len(ids))):
    f=encode_items(enc,x.cuda(),seeds).cpu().numpy();features[position:position+len(f)]=f;position+=len(f)
  del enc;gc.collect();torch.cuda.empty_cache();np.save(out/'warm_features.npy',features);results=[]
  for seed in [42,43]:
   seed_everything(seed);head=QualityHead();opt=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
   warm=DataLoader(TensorDataset(torch.from_numpy(features[tr]),torch.from_numpy(g[tr]),target),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));status('warmup',seed=seed)
   for _ in range(8):
    head.train()
    for x,geom,t in warm:
     opt.zero_grad(set_to_none=True);loss=(torch.nn.functional.binary_cross_entropy_with_logits(head(x,geom),t,pos_weight=pw,reduction='none')*lw).sum(1).mean()
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite warm loss')
     loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
    scheduler.step()
   head_state=copy.deepcopy(head.state_dict());del head,opt,scheduler,warm
   for arm,adapt in [('frozen',False),('full',True)]:
    seed_everything(seed);head=QualityHead();head.load_state_dict(head_state);model=Standalone(encoder(),head,adapt).cuda();seed_everything(seed);torch.cuda.reset_peak_memory_stats();status('training',arm=arm,seed=seed)
    frozen_before={n:hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() for n,p in model.encoder.named_parameters()} if not adapt else None
    training=train(model,loader(tr,seed,True),pw.cuda(),lw.cuda(),3)
    if not adapt:
     for n,p in model.encoder.named_parameters():
      if p.grad is not None or hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()!=frozen_before[n]:raise RuntimeError('Frozen control changed')
    model.eval();pred=[]
    with torch.inference_mode():
     for x,geom,_,seeds in loader(np.r_[cal,screen]):pred.append(model(x.cuda(),geom.cuda(),seeds).sigmoid().cpu().numpy())
    p=np.concatenate(pred);a,r,t,_=optimize_quality_blend(y[cal],p[:500]);metrics=competition_score(y[screen],enforce_quality_consistency(p[500:],a,r)>=t)
    from sklearn.metrics import average_precision_score
    aps={label:float(average_precision_score(y[screen,i],p[500:,i])) for i,label in enumerate(TARGET_COLUMNS)}
    np.savez_compressed(out/f'{arm}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],thresholds=t,quality_alpha=a,quality_rule=r)
    torch.save({'encoder':model.encoder.state_dict(),'head':model.head.state_dict(),'geometry_mean':data['geometry_mean'],'geometry_std':data['geometry_std'],'seed':seed,'arm':arm,'revision':REVISION,'alpha':a,'rule':r,'thresholds':t},out/f'{arm}_{seed}.pt')
    results.append({'arm':arm,'seed':seed,'metrics':metrics,'ap':aps,'training':training});(out/'results.json').write_text(json.dumps(results,indent=2));del model;gc.collect();torch.cuda.empty_cache()
  arrays={};predictions={}
  for arm in ['frozen','full']:
   for seed in [42,43]:
    d=np.load(out/f'{arm}_{seed}.npz');arrays[arm,seed]=d;predictions[arm,seed]=enforce_quality_consistency(d['probabilities'][500:],float(d['quality_alpha']),str(d['quality_rule']))>=d['thresholds']
  rng=np.random.default_rng(20260906);values=[]
  for _ in range(200):
   ix=rng.integers(0,len(screen),len(screen));values.append(float(np.mean([competition_score(y[screen][ix],predictions['full',s][ix])['score']-competition_score(y[screen][ix],predictions['frozen',s][ix])['score'] for s in [42,43]])))
  delta=[next(r for r in results if r['arm']=='full' and r['seed']==s)['metrics']['score']-next(r for r in results if r['arm']=='frozen' and r['seed']==s)['metrics']['score'] for s in [42,43]]
  (out/'paired_ci.json').write_text(json.dumps({'score_deltas':delta,'mean_delta':float(np.mean(delta)),'fixed_calibration_paired_percentile95':np.quantile(values,[.025,.975]).tolist(),'replicates':200},indent=2))
  lookup={(row['arm'],row['seed']):row for row in results}
  ap_delta={label:float(np.mean([lookup['full',seed]['ap'][label]-lookup['frozen',seed]['ap'][label] for seed in [42,43]])) for label in TARGET_COLUMNS}
  target_delta=float(np.mean([ap_delta['OUTPUT:'+label] for label in ['open','intersection','lowpoly']]))
  absolute=float(np.mean([lookup['full',seed]['metrics']['score'] for seed in [42,43]]))
  decision={'mean_score_delta':float(np.mean(delta)),'seed_score_deltas':delta,'mean_ap_deltas':ap_delta,'target_defect_mean_ap_delta':target_delta,'mean_full_score':absolute,'absolute_screen_floor':13.47,'advance':bool(np.mean(delta)>=.30 and min(delta)>0 and ap_delta['OUTPUT:quality']>=0 and target_delta>0 and absolute>=13.47)}
  (out/'decision.json').write_text(json.dumps(decision,indent=2))
  names=['provenance.json','smoke.json','results.json','paired_ci.json','decision.json']+[f'{a}_{s}.{ext}' for a in ['frozen','full'] for s in [42,43] for ext in ['npz','pt']]
  inventory={'complete':True,'package_manifest_sha256':sha(package/'manifest.json'),'files':{n:{'bytes':(out/n).stat().st_size,'sha256':sha(out/n)} for n in names}}
  temp=out/'artifacts_manifest.json.tmp';temp.write_text(json.dumps(inventory,indent=2));temp.replace(out/'artifacts_manifest.json');status('complete',exitcode=0)
 except Exception as e:status('failed',error=str(e));raise

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','run']);ap.add_argument('--package',default='reports/single19_openshape_package');ap.add_argument('--manifest',default='reports/siglip_quality_rank_control/manifest.json');ap.add_argument('--data',default='data/AIC_data');ap.add_argument('--weights',default='data/pretrained/openshape_no_lvis/model.pt');ap.add_argument('--support',default='/tmp/openshape_demo_support');ap.add_argument('--points-cache');ap.add_argument('--output',default='models_research/single19_openshape_compact');args=ap.parse_args();prepare(args) if args.mode=='prepare' else run(args)
if __name__=='__main__':main()
