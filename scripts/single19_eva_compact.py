"""Isolated EVA02 vs SigLIP architecture gate at matched448. No downloads; explicit prepare/run modes."""
import argparse,hashlib,json,os,sys,time,gc,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,TensorDataset
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.data import split_six_views
from scripts.finetune_dinov2 import cache_transform
from scripts.train import seed_everything

SPECS={
 'so400m':('vit_so400m_patch16_siglip_384.v2_webli','5269a45a3c4b03a8efae511eac9bcacdf4bf55e9',1152),
 'eva_l':('eva02_large_patch14_448.mim_m38m_ft_in22k_in1k','fae13da496eea422cb162dfdb693dc125b68f04d',1024)}

WEIGHT_SHA={'so400m':'542bac8ad54c1effc887315d3d6448fed01a26c900064bc47f342ed5e3e5fb62','eva_l':'1b54182f1f92613b96bc9e325f3795bde38bd1708233bb77a07d5c52eed2d638'}

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

CURRENT_BUNDLE_SHA='8467bd42eda72a35d7b9d170e166b966c2ef3dc171cf9ed2278f3266c241d50a'
RESTORE_MANIFEST_SHA='40678d0df9c69741c6437ac6f5282dfccef1377c04df7da8303e5b07428c0604'

DISK_REQUIRED_BYTES=28000000000
WEIGHT_ALLOW_PATTERNS=['model.safetensors','config.json']

def validate_disk(path):
 existing=Path(path)
 while not existing.exists():existing=existing.parent
 free=shutil.disk_usage(existing).free
 if free<DISK_REQUIRED_BYTES:raise RuntimeError('Require28GB free local disk; no download or training')
 return free

def validate_current_cache(restored):
 root=Path(restored)
 if sha(root/'bundle_manifest.json')!=CURRENT_BUNDLE_SHA:raise ValueError('Current fast-cache bundle identity mismatch')
 marker=json.loads((root/'images_complete.json').read_text())
 if marker.get('rows')!=8964 or marker.get('all_sha256_verified') is not True:raise ValueError('Current fast-cache image completion mismatch')
 done=json.loads((root/'complete.json').read_text())
 if done.get('stage')!='complete' or done.get('exitcode')!=0:raise ValueError('Current training has not authoritatively completed')
 return {'cache_mode':'current-fast','bundle_manifest_sha256':CURRENT_BUNDLE_SHA,'images_complete':marker,'previous_training_complete':done}

def validate_restore(restored):
 marker=json.loads((Path(restored)/'drive_cache_v2_complete.json').read_text())
 expected={'complete':True,'verified':True,'rows':8964,'files':9045,'archives':20,'manifest_sha256':RESTORE_MANIFEST_SHA}
 if any(marker.get(k)!=v for k,v in expected.items()):raise ValueError('Pinned v2 restore completion mismatch')
 return marker

ARTIFACT_NAMES=['provenance.json','results.json','decision.json','paired_ci.json','so400m_smoke.json','eva_l_smoke.json']+[f'{key}_{seed}{suffix}' for key in ['so400m','eva_l'] for seed in [42,43] for suffix in ['.npz','_adapter.pt']]

def verify_artifacts(root,manifest):
 root=Path(root)
 if manifest.get('complete') is not True or set(manifest.get('files',{}))!=set(ARTIFACT_NAMES):raise ValueError('Incomplete artifact inventory')
 for name,record in manifest['files'].items():
  path=root/name
  if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():raise ValueError('Missing or unsafe artifact: '+name)
  if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:raise ValueError('Artifact size/hash mismatch: '+name)
 return manifest

def write_artifacts(root,package,archive):
 root,package,archive=Path(root),Path(package),Path(archive)
 files={}
 for name in ARTIFACT_NAMES:
  path=root/name
  if not path.is_file():raise FileNotFoundError('Required artifact missing: '+name)
  files[name]={'bytes':path.stat().st_size,'sha256':sha(path)}
 record={'complete':True,'files':files,'package_manifest_sha256':sha(package/'manifest.json'),'package_archive_sha256':sha(archive),'source_sha256':sha(package/'scripts/single19_eva_compact.py')}
 verify_artifacts(root,record)
 temporary=root/'artifacts_manifest.json.tmp'
 with temporary.open('x') as f:
  json.dump(record,f,indent=2);f.flush();os.fsync(f.fileno())
 temporary.replace(root/'artifacts_manifest.json')
 return record

def validate_split(ids,folds,lengths):
 if lengths!=[1553,500,1021] or len(ids)!=3074 or len(set(ids))!=3074:raise ValueError('Wrong compact IDs/counts')
 if not np.all(np.asarray(folds)[:1553]==2) or not np.all(np.asarray(folds)[1553:]==1):raise ValueError('Train/cal/screen fold contamination')
 return np.arange(1553),np.arange(1553,2053),np.arange(2053,3074)

def validate_weights(path,key):
 name,revision,_=SPECS[key];p=Path(path)
 if p.name!='model.safetensors' or p.parent.name!=revision or p.parent.parent.name!='snapshots' or p.parent.parent.parent.name!='models--timm--'+name:
  raise ValueError('Expected exact HF snapshot path for '+key)
 if not p.is_file():raise FileNotFoundError('Prestage exact pinned weights; runner never downloads: '+str(p))
 return p

def transform_config(key):
 if key not in SPECS:raise ValueError('Unknown model')
 return {'size':448,'mean':[.48145466,.4578275,.40821073] if key=='eva_l' else [.5]*3,'std':[.26862954,.26130258,.27577711] if key=='eva_l' else [.5]*3}

def descriptor_tokens(backbone,tokens):
 pooled=backbone.forward_head(tokens,pre_logits=True)
 patch=tokens[:,int(getattr(backbone,'num_prefix_tokens',0)):]
 return torch.cat([pooled,patch.mean(1)],1)

def enable_adaptation(backbone):
 backbone.requires_grad_(False)
 for block in backbone.blocks[-4:]:block.requires_grad_(True)
 for name in ['norm','fc_norm','attn_pool']:
  module=getattr(backbone,name,None)
  if module is not None:module.requires_grad_(True)

def auxiliary_parameter(backbone):
 for name in ['attn_pool','fc_norm','norm']:
  module=getattr(backbone,name,None)
  if module is not None:
   parameter=next(module.parameters(),None)
   if parameter is not None:return parameter
 raise ValueError('Missing trainable pooling/normalization tensor')

class Images(Dataset):
 def __init__(self,ids,g,y,paths,key):
  self.ids=ids;self.g=g;self.y=y;self.paths=paths
  self.transform=cache_transform(transform_config(key))
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  from PIL import Image
  with Image.open(self.paths[self.ids[i]]) as image:x=torch.stack([self.transform(v.convert('RGB')) for v in split_six_views(image)])
  return x,torch.from_numpy(self.g[i]),torch.from_numpy(self.y[i])

class Net(nn.Module):
 def __init__(self,key,weights,geometry_dim):
  super().__init__();import timm
  name,_,width=SPECS[key]
  self.backbone=timm.create_model(name,pretrained=True,num_classes=0,img_size=448,pretrained_cfg_overlay={'file':str(validate_weights(weights,key))})
  enable_adaptation(self.backbone)
  self.head=FrozenViewHead(width*2,geometry_dim)
 def descriptor(self,x):
  with torch.amp.autocast('cuda',enabled=x.is_cuda):
   tokens=self.backbone.forward_features(x.flatten(0,1))
   features=descriptor_tokens(self.backbone,tokens)
  return features.to(torch.float16).float().reshape(len(x),6,-1)
 def forward(self,x,g):return self.head(self.descriptor(x),g.float())

def matched_head(image_dim,geometry_dim,seed):
 # Shared equal-shaped tensors come from the same reference RNG; input projections differ.
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(seed);reference=FrozenViewHead(2304,geometry_dim)
  torch.manual_seed(seed);head=FrozenViewHead(image_dim,geometry_dim)
  state=head.state_dict();ref=reference.state_dict()
  for name in state:
   if state[name].shape==ref[name].shape:state[name]=ref[name].clone()
  head.load_state_dict(state)
 return head

def prepare(args):
 from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
 from scripts.screen_feature_ideas import masked_geometry
 out=Path(args.package)
 if out.exists():raise FileExistsError(out)
 manifest=json.loads(Path(args.manifest).read_text());parts=[manifest['parts'][k]['ids'] for k in ['train','calibration','screen']];ids=sum(parts,[])
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy();tr,cal,screen=validate_split(ids,folds,list(map(len,parts)))
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
 g=frame.fillna(median).to_numpy(np.float32);mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10)
 selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];g=masked_geometry(g,cleaner.columns,selected)
 from src.paths import build_file_index,resolve_split_dir
 paths=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.png')
 png_hash={i:sha(paths[i]) for i in ids}
 out.mkdir(parents=True)
 np.savez_compressed(out/'data.npz',ids=np.array(ids),folds=folds,y=y,g=g)
 (out/'geometry.json').write_text(json.dumps({'columns':cleaner.columns,'median':median.tolist(),'mean':mean.tolist(),'std':std.tolist(),'selected':selected,'fit_rows':'train1553only'}))
 # Stage an isolated source bundle; all transitive project imports remain the reviewed source version.
 import shutil
 for directory in ['src','scripts']:
  target=out/directory;target.mkdir()
  for p in Path(directory).glob('*.py'):
   if directory=='src' or p.name in ['single19_eva_compact.py','finetune_dinov2.py','train.py','screen_feature_ideas.py']:shutil.copy2(p,target/p.name)
 config={'required_disk_bytes':DISK_REQUIRED_BYTES,'weight_allow_patterns':WEIGHT_ALLOW_PATTERNS,'parts':dict(zip(['train','calibration','screen'],parts)),'lengths':list(map(len,parts)),'png_sha256':png_hash,'models':SPECS,'seeds':[42,43],'head_epochs':8,'head_batch':64,'fine_epochs':1,'scheduler_horizon':3,'fine_batch':1,'accumulation':8,'workers':2,'loss':'metric','normal_flip':False,'gradient_checkpointing':False,'required_free_gib':8,'allocator_cap_gib':7,'image_size':448,'transforms':{k:transform_config(k) for k in SPECS},'source_manifest_sha256':sha(args.manifest),'source_selection_sha256':sha('models_stat_v1/selection.json'),'matched_head_init':'Equal-shaped head tensors copied from seeded2304 reference; global RNG restored/reset before warmup; unequal input-projection tensors remain architecture-specific','note':'Reused development screen; label-aware historical feature selection. Architecture comparison: EVAavg+patchmean2048vsSigLIPattnpool+patchmean2304, native normalizations differ; same448fullframe. Head dimensionality varies2048vs2304; equal hidden widths, not equal parameter count.'}
 (out/'config.json').write_text(json.dumps(config,indent=2))
 hashes={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
 (out/'manifest.json').write_text(json.dumps({'sha256':hashes},indent=2));print('PREPARED',out,flush=True)

def fingerprint_frozen(model):
 return {n:hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for n,p in model.backbone.named_parameters() if not p.requires_grad}

def optimize_epoch(model,loader,pw,lw,steps=None,smoke=False):
 model.train();model.backbone.eval()
 opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},{'params':model.head.parameters(),'lr':5e-5}],weight_decay=.01)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
 total=len(loader) if steps is None else min(len(loader),steps);opt.zero_grad(set_to_none=True)
 tracked=next(p for p in model.backbone.blocks[-4].parameters());pool=auxiliary_parameter(model.backbone)
 before=tracked.detach().cpu().clone() if smoke else None;pool_before=pool.detach().cpu().clone() if smoke else None
 frozen=fingerprint_frozen(model) if smoke else None;start=time.monotonic()
 for step,(x,g,y) in enumerate(loader):
  if step>=total:break
  logits=model(x.cuda(),g.cuda());loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,y.cuda(),pos_weight=pw,reduction='none')*lw).sum(1).mean()
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
  window=min(8,total-step//8*8);scaler.scale(loss/window).backward()
  if (step+1)%8==0 or step+1==total:
   scaler.unscale_(opt)
   if smoke:
    for p in [tracked,pool]:
     if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum()==0:raise FloatingPointError('Missing actual backbone/pool gradient')
   torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
  if (step+1)%50==0 or step+1==total:print('TRAIN',step+1,total,'loss',float(loss.detach()),'seconds',time.monotonic()-start,flush=True)
 scheduler.step()
 if smoke:
  if torch.equal(before,tracked.detach().cpu()) or torch.equal(pool_before,pool.detach().cpu()):raise RuntimeError('No actual update')
  if frozen!=fingerprint_frozen(model) or any(p.grad is not None for p in model.backbone.parameters() if not p.requires_grad):raise RuntimeError('Frozen parameters changed')
 return {'steps':total,'scheduler_horizon':scheduler.T_max,'last_lr':scheduler.get_last_lr(),'peak_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.monotonic()-start,'smoke_updates_and_frozen_invariance':smoke}

def run(args):
 review=json.loads(Path(args.review).read_text())
 if review.get('status')!='pass' or review.get('package_manifest_sha256')!=sha(Path(args.package)/'manifest.json'):raise ValueError('Exact independent EVA package review required')
 free_disk_before=validate_disk(Path(args.output).parent)
 package=Path(args.package).resolve();archive=Path(args.package_archive).resolve()
 if not archive.is_file():raise FileNotFoundError('Exact staged package archive required for result provenance')
 archive_sha_before=sha(archive)
 if review.get('package_archive_sha256')!=archive_sha_before:raise ValueError('Archive differs from exact independent review')
 config=json.loads((package/'config.json').read_text())
 for name,h in json.loads((package/'manifest.json').read_text())['sha256'].items():
  p=package/name
  if not p.resolve().is_relative_to(package) or sha(p)!=h:raise ValueError('Package hash mismatch: '+name)
 if Path(__file__).resolve()!=package/'scripts/single19_eva_compact.py':raise ValueError('Run the bundled script, not mutable shared code')
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
 data=np.load(package/'data.npz',allow_pickle=False);ids=data['ids'].tolist();g=data['g'];y=data['y'];tr,cal,screen=validate_split(ids,data['folds'],config['lengths'])
 if ids!=sum([config['parts'][k] for k in ['train','calibration','screen']],[]):raise ValueError('Manifest order mismatch')
 if not np.isfinite(g).all() or not np.isfinite(y).all():raise ValueError('Invalid package values')
 restored=Path(args.restored)
 restore_record=validate_current_cache(restored) if args.cache_mode=='current-fast' else validate_restore(restored)
 from src.paths import build_file_index
 paths=build_file_index(restored/'images','.png')
 for i in ids:
  if i not in paths or sha(paths[i])!=config['png_sha256'][i]:raise ValueError('PNG hash mismatch: '+i)
 weights={k:validate_weights(Path(args.hf_cache)/('models--timm--'+spec[0])/'snapshots'/spec[1]/'model.safetensors',k) for k,spec in SPECS.items()}
 for key,p in weights.items():
  if sha(p)!=WEIGHT_SHA[key]:raise ValueError('Official pinned safetensors SHA mismatch: '+key)
 out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 out.mkdir(parents=True);(out/'claim').write_text(str(os.getpid()))
 if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
 torch.set_num_threads(2);device=torch.cuda.get_device_properties(0);torch.cuda.set_per_process_memory_fraction(config['allocator_cap_gib']*2**30/device.total_memory)
 def memory_gate():
  free,_=torch.cuda.mem_get_info()
  if free<config['required_free_gib']*2**30:raise RuntimeError('Need8GiB free; no automatic wait or restart')
 def status(stage,**kw):
  r={'stage':stage,'time':time.time(),**kw};(out/'status.json').write_text(json.dumps(r));print(json.dumps(r),flush=True)
 def dataset(ix,key):return Images([ids[i] for i in ix],g[ix],y[ix],paths,key)
 def dl(ix,key,seed=42,shuffle=False):return DataLoader(dataset(ix,key),batch_size=1,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),num_workers=2,persistent_workers=True)
 target=torch.from_numpy(y[tr]);pos=target.sum(0);pw=((len(tr)-pos)/pos.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(target)
 try:
  provenance={'free_disk_before_bytes':free_disk_before,'disk_required_bytes':DISK_REQUIRED_BYTES,'weight_allow_patterns':WEIGHT_ALLOW_PATTERNS,'restore':restore_record,'official_weight_sha256':WEIGHT_SHA,'config':config,'package_manifest_sha256':sha(package/'manifest.json'),'weights_sha256':{k:sha(p) for k,p in weights.items()},'device':device.name}
  (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
  # Both actual smokes must pass before any full descriptor extraction or fitting.
  for key in SPECS:
   memory_gate();seed_everything(42);torch.cuda.reset_peak_memory_stats();status('smoke',model=key)
   model=Net(key,weights[key],g.shape[1]).cuda();audit=optimize_epoch(model,dl(tr[:2],key),pw.cuda(),lw.cuda(),steps=2,smoke=True)
   if audit['peak_bytes']>config['allocator_cap_gib']*2**30:raise RuntimeError('Smoke cap failed')
   (out/(key+'_smoke.json')).write_text(json.dumps(audit,indent=2));del model;gc.collect();torch.cuda.empty_cache()
  results=[]
  for key,spec in SPECS.items():
   memory_gate();seed_everything(42);model=Net(key,weights[key],g.shape[1]).cuda().eval();status('extracting',model=key)
   cache=np.lib.format.open_memmap(out/(key+'_features.npy'),mode='w+',dtype=np.float16,shape=(len(ids),6,2*spec[2]))
   with torch.inference_mode():
    for row,(x,_,_) in enumerate(dl(np.arange(len(ids)),key)):cache[row]=model.descriptor(x.cuda()).cpu().numpy()[0]
   cache.flush();del model;gc.collect();torch.cuda.empty_cache()
   for seed in config['seeds']:
    seed_everything(seed);head=matched_head(2*spec[2],g.shape[1],seed);seed_everything(seed);opt=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
    warm=DataLoader(TensorDataset(torch.from_numpy(np.array(cache[tr],dtype=np.float32)),torch.from_numpy(g[tr]),target),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    status('head_warmup',model=key,seed=seed)
    for epoch in range(8):
     head.train()
     for x,geom,t in warm:
      opt.zero_grad(set_to_none=True);loss=(torch.nn.functional.binary_cross_entropy_with_logits(head(x,geom),t,pos_weight=pw,reduction='none')*lw).sum(1).mean()
      if not torch.isfinite(loss):raise FloatingPointError('Nonfinite warmup')
      loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
     scheduler.step()
    headstate={n:p.detach().clone() for n,p in head.state_dict().items()};del head,opt,scheduler,warm
    memory_gate();seed_everything(seed);model=Net(key,weights[key],g.shape[1]).cuda();model.head.load_state_dict(headstate)
    # Width-dependent initialization consumes different RNG: reset once more before training.
    seed_everything(seed);torch.cuda.reset_peak_memory_stats();status('finetuning',model=key,seed=seed)
    audit=optimize_epoch(model,dl(tr,key,seed,True),pw.cuda(),lw.cuda())
    model.eval();pred=[]
    with torch.inference_mode():
     for x,geom,_ in dl(np.r_[cal,screen],key):pred.append(model(x.cuda(),geom.cuda()).sigmoid().cpu().numpy())
    p=np.concatenate(pred)
    from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
    from sklearn.metrics import average_precision_score
    a,r,t,_=optimize_quality_blend(y[cal],p[:len(cal)]);metrics=competition_score(y[screen],enforce_quality_consistency(p[len(cal):],a,r)>=t)
    row={'model':key,'seed':seed,'metrics':metrics,'quality_ap':float(average_precision_score(y[screen,-1],p[len(cal):,-1])),'training':audit};results.append(row)
    np.savez_compressed(out/f'{key}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],thresholds=t,quality_alpha=a,quality_rule=r)
    torch.save({'trainable_state':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'model':spec,'geometry_package':provenance['package_manifest_sha256'],'seed':seed,'alpha':a,'rule':r,'thresholds':t},out/f'{key}_{seed}_adapter.pt')
    (out/'results.json').write_text(json.dumps(results,indent=2));del model;gc.collect();torch.cuda.empty_cache()
  deltas=[next(r for r in results if r['model']=='eva_l' and r['seed']==s)['metrics']['score']-next(r for r in results if r['model']=='so400m' and r['seed']==s)['metrics']['score'] for s in config['seeds']]
  apdelta=float(np.mean([r['quality_ap'] for r in results if r['model']=='eva_l'])-np.mean([r['quality_ap'] for r in results if r['model']=='so400m']))
  decision={'score_deltas':deltas,'mean_delta':float(np.mean(deltas)),'mean_quality_ap_delta':apdelta,'advance':bool(np.mean(deltas)>=.15 and min(deltas)>0 and apdelta>=0)}
  (out/'decision.json').write_text(json.dumps(decision,indent=2))
  from src.metrics import competition_score,enforce_quality_consistency
  predictions={}
  for key in SPECS:
   for seed in config['seeds']:
    d=np.load(out/f'{key}_{seed}.npz',allow_pickle=False)
    predictions[key,seed]=enforce_quality_consistency(d['probabilities'][500:],float(d['quality_alpha']),str(d['quality_rule']))>=d['thresholds']
  rng=np.random.default_rng(20260906);bootstrap=[]
  for _ in range(200):
   ix=rng.integers(0,len(screen),len(screen));bootstrap.append(float(np.mean([competition_score(y[screen][ix],predictions['eva_l',s][ix])['score']-competition_score(y[screen][ix],predictions['so400m',s][ix])['score'] for s in config['seeds']])))
  (out/'paired_ci.json').write_text(json.dumps({'mean_delta':decision['mean_delta'],'percentile_95':np.quantile(bootstrap,[.025,.975]).tolist(),'bootstrap_replicates':200,'resampling':'same screen rows jointly across both seeds and models; standard calibration thresholds fixed'},indent=2))
  if sha(archive)!=archive_sha_before:raise ValueError('Staged archive changed during execution')
  write_artifacts(out,package,archive)
  status('complete',decision=decision)
 except Exception as e:status('failed',error=str(e));raise

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','run']);ap.add_argument('--package',default='reports/single19_eva_compact_package');ap.add_argument('--package-archive',default='/content/single19_eva_transfer/package.tar.gz');ap.add_argument('--manifest',default='reports/siglip_quality_rank_control/manifest.json');ap.add_argument('--cache-mode',choices=['v2','current-fast'],default='v2');ap.add_argument('--restored',default='/content/single19_restored');ap.add_argument('--hf-cache',default=str(Path.home()/'.cache/huggingface/hub'));ap.add_argument('--review',default='/content/single19_eva_transfer/review.json');ap.add_argument('--output',default='/content/single19_eva_compact_result');args=ap.parse_args()
 prepare(args) if args.mode=='prepare' else run(args)
if __name__=='__main__':main()
