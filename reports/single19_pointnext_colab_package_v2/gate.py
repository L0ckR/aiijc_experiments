"""Explicit isolated-venv runner; native equivalence -> two optimizer-step smoke -> gate."""
import os,sys,json,hashlib,argparse,time,copy,gc,signal,subprocess,fcntl
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from safetensors.torch import load_file
import torch_pointcloud as tp
import torch_cluster,torch_scatter
import torch_pointcloud.layers.pointnext_blocks as blocks
from reference import cpu_fps,cpu_radius
from metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from sklearn.metrics import average_precision_score
LABELS=['abstract','artifacts','intersection','lowpoly','noisy','open','partial','scale','set','simple','quality']
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,v):
 t=Path(str(p)+'.tmp')
 with t.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
def packed(x):return x.reshape(-1,3),torch.arange(len(x),device=x.device).repeat_interleave(x.shape[1])
def embed(m,x):
 pos,b=packed(x);n,p,b=m.forward_features(pos,pos,b);return m.forward_head(n,p,b,pre_logits=True)
def edge_set(e):return set(zip(e[0].cpu().tolist(),e[1].cpu().tolist()))
def native_checks(real,device):
 # CPU KDTree has a documented arbitrary truncation order. CUDA/reference must match exactly.
 gen=torch.Generator().manual_seed(87);synthetic=torch.rand(2,80,3,generator=gen);synthetic[0,1]=synthetic[0,0]
 fixtures=[synthetic,real.cpu()];records=[]
 for fixture in fixtures:
  pos,b=packed(fixture);ref=cpu_fps(pos,b,.5,False);got=torch_cluster.fps(pos.to(device),b.to(device),ratio=.5,random_start=False).cpu()
  if not torch.equal(ref,got):raise RuntimeError('Native/reference FPS mismatch; no training')
  for radius in [.15,2.]:
   q=pos[ref];qb=b[ref];expected=cpu_radius(pos,q,radius,b,qb,32);actual=torch_cluster.radius(pos.to(device),q.to(device),radius,b.to(device),qb.to(device),max_num_neighbors=32)
   if device=='cpu':
    full=cpu_radius(pos,q,radius,b,qb,len(pos));native_full=torch_cluster.radius(pos,q,radius,b,qb,max_num_neighbors=len(pos))
    if edge_set(full)!=edge_set(native_full):raise RuntimeError('CPU uncapped radius membership mismatch')
    if not edge_set(actual).issubset(edge_set(full)) or not torch.equal(torch.bincount(actual[0],minlength=len(q)),torch.bincount(expected[0],minlength=len(q))):raise RuntimeError('CPU truncated subset/count mismatch')
   elif edge_set(expected)!=edge_set(actual):raise RuntimeError('CUDA/reference exact truncation mismatch; no training')
  values=torch.arange(len(pos)*3,dtype=torch.float32).reshape(-1,3);expected=torch.stack([values[b==i].max(0).values for i in b.unique()]);got=torch_scatter.scatter(values.to(device),b.to(device),dim=0,reduce='max').cpu()
  if not torch.equal(expected,got):raise RuntimeError('Native/reference scatter mismatch')
  records.append({'rows':len(pos),'fps_exact':True,'radius_uncapped_sets_exact':True,'radius_truncated_sets_exact':device!='cpu','cpu_truncation_contract':'KDTree unordered valid subset/count; not input-order equality' if device=='cpu' else None,'scatter_exact':True})
 return records
class Head(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.LayerNorm(1030),nn.Linear(1030,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,11))
 def forward(self,x,g):return self.net(torch.cat([x,g],1))
class Model(nn.Module):
 def __init__(self,e,h,adapt):super().__init__();self.encoder=e;self.head=h;self.adapt=adapt;e.requires_grad_(adapt)
 def train(self,mode=True):super().train(mode);self.encoder.eval();return self
 def forward(self,x,g):
  if self.adapt:f=embed(self.encoder,x)
  else:
   with torch.no_grad():f=embed(self.encoder,x)
  return self.head(f,g)
def seed(s):torch.manual_seed(s);torch.cuda.manual_seed_all(s);np.random.seed(s)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--package',required=True);ap.add_argument('--points-cache',required=True);ap.add_argument('--output',required=True);ap.add_argument('--lease',required=True);ap.add_argument('--priority-proof',required=True);a=ap.parse_args()
 if not a.execute:print('INERT');return
 priority=['Giant','EVA','TRELLIS','TripoSG','PointNeXt-v2'];proof=Path(a.priority_proof)
 if not proof.is_file() or json.loads(proof.read_text()).get('completed_before')!=priority[:-1]:raise RuntimeError('Priority unavailable; fail closed')
 lease_file=Path(a.lease)
 if not lease_file.is_file():raise RuntimeError('Shared lease unavailable; fail closed')
 lease_fd=lease_file.open('r+')
 try: fcntl.flock(lease_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: raise RuntimeError('Shared lease busy; fail closed')
 torch.set_num_threads(2);pkg=Path(a.package).resolve();manifest=json.loads((pkg/'manifest.json').read_text())
 if {str(p.relative_to(pkg)) for p in pkg.rglob('*') if p.is_file()}!=set(manifest['sha256'])|{'manifest.json'}:raise ValueError('Unexpected package files')
 for p,h in manifest['sha256'].items():
  target=pkg/p
  if not target.resolve().is_relative_to(pkg) or target.is_symlink() or sha(target)!=h:raise ValueError('Package pin mismatch')
 cfg=json.loads((pkg/'config.json').read_text());cache=Path(a.points_cache);record=json.loads((cache/'complete.json').read_text())
 if sha(cache/'complete.json')!=cfg['point_cache_manifest_sha256'] or sha(cache/'points.npy')!=record['points_sha256']:raise ValueError('Point-cache hash mismatch')
 d=np.load(pkg/'data.npz',allow_pickle=False);ids=d['ids'].tolist();y=d['y'];g=d['g'];points=np.load(cache/'points.npy',mmap_mode='r');tr=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074)
 if ids!=record['ids'] or ids!=sum([cfg['parts'][k] for k in ['train','calibration','screen']],[]) or len(set(ids))!=3074 or not (d['folds'][:1553]==2).all() or not (d['folds'][1553:]==1).all():raise ValueError('Exact split/cache identity mismatch')
 if points.shape!=(3074,6,10000) or y.shape!=(3074,11) or g.shape!=(3074,6):raise ValueError('Shape mismatch')
 for i,item in enumerate(ids):
  if hashlib.sha256(points[i].tobytes()).hexdigest()!=record['point_row_sha256'][item] or not np.isfinite(points[i]).all():raise ValueError('Invalid row')
 raw=d['raw_geometry'];mean=raw[tr].mean(0);std=raw[tr].std(0).clip(1e-6)
 if not np.array_equal(g,np.clip((raw-mean)/std,-10,10)):raise ValueError('Train-only geometry mismatch')
 if torch.__version__!='2.5.1+cu124' or torch.version.cuda!='12.4':raise ValueError('Wrong isolated Torch build')
 out=Path(a.output)
 if out.exists():raise FileExistsError('Fresh output required')
 out.mkdir();(out/'claim').write_text(str(os.getpid()))
 def status(stage,**kw):atomic(out/'status.json',{'stage':stage,'time':time.time(),**kw});print(stage,kw,flush=True)
 def timeout(*_):raise TimeoutError('PointNeXt total runtime deadline')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(14400)
 try:
  def encoder():
   m=tp.create_model(cfg['model_short'],task='classification',pretrained=False);s=load_file(str(pkg/'model.safetensors'))
   if len(s)!=96:raise ValueError('Expected96weights/buffers')
   m.load_state_dict(s,strict=True);return m.eval()
  e=encoder();real=torch.tensor(np.array(points[:2,:3,:].transpose(0,2,1),copy=True));pos,b=packed(real);ix=cpu_fps(pos,b,.1024,False);real=pos[ix].reshape(2,1024,3);status('native_cpu_equivalence');cpu_check=native_checks(real,'cpu')
  # Verify entire pretrained embeddings using the explicit original reference substitution.
  with torch.no_grad():native=embed(e,real)
  oldfps,oldradius,oldpool=blocks.fps,blocks.radius,e.global_pool
  class Max(nn.Module):
   def forward(self,x,b):return torch.stack([x[b==i].max(0).values for i in b.unique()])
  try:
   blocks.fps=cpu_fps;blocks.radius=cpu_radius;e.global_pool=Max()
   with torch.no_grad():reference=embed(e,real)
  finally:blocks.fps,blocks.radius,e.global_pool=oldfps,oldradius,oldpool
  cpu_backend_embedding_delta=float((native-reference).abs().max())
  if not torch.isfinite(native).all() or not torch.isfinite(reference).all():raise ValueError('Nonfinite CPU pretrained embedding')
  active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
  if active:raise RuntimeError('Dedicated idle GPU required; another process is active')
  if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('Dedicated T4 required')
  free,total=torch.cuda.mem_get_info()
  if free<4.5*2**30:raise RuntimeError('Need4.5GiB free before GPU smoke')
  torch.cuda.set_per_process_memory_fraction(3.5*2**30/total);gpu_check=native_checks(real,'cuda')
  with torch.no_grad():gpu_embedding=embed(e.cuda(),real.cuda()).cpu()
  if not torch.allclose(gpu_embedding,reference,rtol=3e-4,atol=3e-5):raise ValueError('CUDA-native/input-order-reference pretrained embedding mismatch')
  del e
  # Fixed deterministic native FPS cache, no label use; refuse any count mismatch.
  status('native_fps_cache');sampled=np.empty((3074,1024,3),np.float32)
  with torch.no_grad():
   for i in range(3074):
    p=torch.tensor(np.array(points[i,:3].T,copy=True),device='cuda');idx=torch_cluster.fps(p,ratio=.1024,random_start=False)
    if len(idx)!=1024:raise ValueError('FPS point count')
    sampled[i]=p[idx].cpu().numpy()
  target=torch.from_numpy(y[tr]);positive=target.sum(0);pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6);lw=torch.cat([.5*positive[:-1]/positive[:-1].sum(),torch.tensor([.5])])
  def loader(ix,batch=4,shuffle=False,s=42):return DataLoader(TensorDataset(torch.from_numpy(sampled[ix]),torch.from_numpy(g[ix]),torch.from_numpy(y[ix])),batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(s))
  def fit(m,ix,epochs,s,smoke=False):
   opt=torch.optim.AdamW([{'params':m.head.parameters(),'lr':5e-5}]+([{'params':m.encoder.parameters(),'lr':1e-5}] if m.adapt else []),weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3);buffers={n:v.clone() for n,v in m.encoder.named_buffers()};params=list(m.encoder.named_parameters());selected=[params[0],next((n,p) for n,p in reversed(params) if p.requires_grad and p.ndim>1 and n.startswith('global_sa.'))] if m.adapt else [];before={n:p.detach().clone() for n,p in selected};head_parameter=next(m.head.parameters());head_before=head_parameter.detach().clone();updates=0
   for epoch in range(epochs):
    m.train();opt.zero_grad(set_to_none=True);batches=loader(ix,shuffle=True,s=s);steps=len(batches)
    for step,(x,geom,t) in enumerate(batches):
     loss=(torch.nn.functional.binary_cross_entropy_with_logits(m(x.cuda(),geom.cuda()),t.cuda(),pos_weight=pw.cuda(),reduction='none')*lw.cuda()).sum(1).mean();window=min(4,steps-(step//4)*4)
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
     (loss/window).backward()
     if (step+1)%4==0 or step+1==steps:
      if smoke and (any(p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0 for _,p in selected) or not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in m.head.parameters())):raise ValueError('Smoke encoder gradients missing')
      torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);updates+=1
    schedule.step();status('epoch',epoch=epoch+1,optimizer_steps=updates)
   if any(not torch.equal(v,buffers[n]) for n,v in m.encoder.named_buffers()):raise ValueError('BN drift')
   if smoke and (updates!=2 or any(torch.equal(p,before[n]) for n,p in selected) or torch.equal(head_parameter,head_before)):raise ValueError('Two optimizer-step smoke failed')
   return {'optimizer_steps':updates,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'epochs':epochs,'horizon':3,'bn_unchanged':True,'smoke_encoder_updates':{n:float((p-before[n]).abs().max()) for n,p in selected} if smoke else None,'smoke_head_update':float((head_parameter-head_before).abs().max()) if smoke else None}
  seed(42);m=Model(encoder(),Head(),True).cuda();torch.cuda.reset_peak_memory_stats();status('native_gpu_smoke');smoke=fit(m,tr[:32],1,42,True)
  if smoke['peak_allocated_bytes']>3.5*2**30:raise RuntimeError('Smoke overcap')
  atomic(out/'smoke.json',{'cpu_native_checks':cpu_check,'gpu_native_checks':gpu_check,'cuda_pretrained_reference_close':True,'cpu_backend_embedding_max_delta':cpu_backend_embedding_delta,'cpu_truncation_differs_by_documented_contract':True,**smoke});del m;gc.collect();torch.cuda.empty_cache()
  # Nothing below runs unless every mandatory prerequisite above passed.
  status('warm_features');e=encoder().cuda();features=[]
  with torch.inference_mode():
   for x,_,_ in loader(np.arange(3074)):features.append(embed(e,x.cuda()).cpu().numpy())
  features=np.concatenate(features);del e;gc.collect();torch.cuda.empty_cache();results=[];binaries={}
  for s in [42,43]:
   seed(s);h=Head();opt=torch.optim.AdamW(h.parameters(),lr=5e-4,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8);warm=DataLoader(TensorDataset(torch.tensor(features[tr]),torch.tensor(g[tr]),target),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(s))
   for _ in range(8):
    h.train()
    for x,geom,t in warm:
     opt.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(h(x,geom),t,pos_weight=pw,reduction='none')*lw).sum(1).mean();loss.backward();torch.nn.utils.clip_grad_norm_(h.parameters(),5,error_if_nonfinite=True);opt.step()
    schedule.step()
   shared=copy.deepcopy(h.state_dict());shared_sha=hashlib.sha256(b''.join(v.numpy().tobytes() for v in shared.values())).hexdigest()
   for arm in ['frozen','adapt']:
    seed(s);h=Head();h.load_state_dict(shared);m=Model(encoder(),h,arm=='adapt').cuda();seed(s);initial={n:p.detach().cpu().clone() for n,p in m.encoder.named_parameters()} if arm=='frozen' else None;torch.cuda.reset_peak_memory_stats();training=fit(m,tr,3,s);m.eval();pred=[]
    if initial and any(p.grad is not None or not torch.equal(p.cpu(),initial[n]) for n,p in m.encoder.named_parameters()):raise ValueError('Frozen encoder changed')
    with torch.inference_mode():
     for x,geom,_ in loader(np.r_[cal,screen]):pred.append(m(x.cuda(),geom.cuda()).sigmoid().cpu().numpy())
    p=np.concatenate(pred);alpha,rule,t,_=optimize_quality_blend(y[cal],p[:500]);binary=enforce_quality_consistency(p[500:],alpha,rule)>=t;binaries[arm,s]=binary;metrics=competition_score(y[screen],binary);aps=average_precision_score(y[screen],p[500:],average=None).tolist();results.append({'arm':arm,'seed':s,'initial_warm_head_sha256':shared_sha,'metrics':metrics,'ap':aps,'training':training});np.savez_compressed(out/f'{arm}_{s}.npz',ids=np.array(ids)[np.r_[cal,screen]],labels=y[np.r_[cal,screen]],probabilities=p,thresholds=t,alpha=alpha,rule=rule);torch.save({'encoder':m.encoder.state_dict(),'head':m.head.state_dict(),'seed':s,'arm':arm},out/f'{arm}_{s}.pt');atomic(out/'results.json',results);del m;gc.collect();torch.cuda.empty_cache()
  lookup={(r['arm'],r['seed']):r for r in results};delta=[lookup['adapt',s]['metrics']['score']-lookup['frozen',s]['metrics']['score'] for s in [42,43]];ap=np.mean([np.array(lookup['adapt',s]['ap'])-lookup['frozen',s]['ap'] for s in [42,43]],0);absolute=np.mean([lookup['adapt',s]['metrics']['score'] for s in [42,43]]);rng=np.random.default_rng(20260906);ci=[]
  for _ in range(200):
   ix=rng.integers(0,1021,1021);ci.append(np.mean([competition_score(y[screen][ix],binaries['adapt',s][ix])['score']-competition_score(y[screen][ix],binaries['frozen',s][ix])['score'] for s in [42,43]]))
  targets={'intersection':2,'lowpoly':3,'noisy':4,'open':5};target_delta={name:float(ap[i]) for name,i in targets.items()}
  atomic(out/'decision.json',{'delta':delta,'mean_delta':float(np.mean(delta)),'quality_ap_delta':float(ap[-1]),'target_defect_ap_delta':target_delta,'absolute_score':float(absolute),'ci95':np.quantile(ci,[.025,.975]).tolist(),'advance':bool(np.mean(delta)>=.3 and min(delta)>0 and ap[-1]>=0 and all(v>0 for v in target_delta.values()) and absolute>=13.47)})
  atomic(out/'artifacts_manifest.json',{'complete':True,'package_manifest_sha256':sha(pkg/'manifest.json'),'sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ['status.json','claim']}});status('complete',exitcode=0)
 except Exception as e:status('failed',error_type=type(e).__name__);raise
if __name__=='__main__':main()
