"""Offline-only domain preparation/training. CPU is default; no allocation on import."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import v2,InterpolationMode
from src.single19_domain import BACKBONE,REVISION,DomainLearner,patchify,sample_patch_mask,reconstruction_loss
from src.data import split_six_views,IMAGENET_MEAN,IMAGENET_STD
from src.config import TARGET_COLUMNS
from src.pretrained_policy import require_open_weights
from scripts.screen_feature_ideas import sample

class NormalRows(Dataset):
 def __init__(self,ids,labels):
  self.ids=ids;self.labels=labels
  self.resize=v2.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True)
 def __len__(self):return len(self.ids)*6
 def __getitem__(self,index):
  item=self.ids[index//6];j=index%6
  with Image.open(Path('data/AIC_data/train')/(item+'.png')) as sheet:view=split_six_views(sheet.convert('RGB'))[j]
  source=v2.functional.to_image(view);fg=(source<245).any(0).float()[None,None]
  foreground=torch.nn.functional.interpolate(fg,size=(224,224),mode='area')[0]
  rgb=self.resize(source).float()/255
  return rgb,foreground,torch.from_numpy(self.labels.loc[item,TARGET_COLUMNS].to_numpy(np.float32))

def fixed_adaptation_ids(labels,manifest_path,seed=20260906):
 manifest=json.loads(Path(manifest_path).read_text());parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']]
 flat=sum(parts,[])
 if len(flat)!=len(set(flat)):raise ValueError('Overlapping fixed-screen IDs')
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').fold
 if not np.all(folds.loc[parts[0]]==2) or not np.all(folds.loc[parts[1]+parts[2]]==1):raise ValueError('Wrong original split')
 y=labels.loc[parts[0],TARGET_COLUMNS].to_numpy(np.float32)
 chosen=sample(np.arange(len(parts[0])),y,512,seed)
 ids=[parts[0][i] for i in chosen]
 if len(ids)!=512 or len(set(ids))!=512 or set(ids)&set(parts[1]+parts[2]):raise ValueError('Adaptation isolation failed')
 return ids,manifest

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--variant',choices=['masked','supervised'],default='masked');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--steps',type=int,default=1000);ap.add_argument('--smoke-steps',type=int,default=0);ap.add_argument('--batch-size',type=int,default=2);ap.add_argument('--early-blocks',type=int,default=2);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--mask-ratio',type=float,default=.5);ap.add_argument('--manifest',default='reports/siglip_quality_rank_control/manifest.json');ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--gpu-memory-gib',type=float,default=3.5);args=ap.parse_args()
 if not 0<args.gpu_memory_gib<=3.5:raise ValueError('GPU memory cap must be in (0,3.5]GiB')
 if not 1<=args.steps<=1000 or not 0<=args.smoke_steps<=8 or args.batch_size<1:raise ValueError('Invalid bounded training budget')
 out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh output required')
 torch.set_num_threads(3);torch.manual_seed(args.seed);np.random.seed(args.seed)
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');ids,manifest=fixed_adaptation_ids(labels,args.manifest)
 require_open_weights(BACKBONE);source=Path.home()/'.cache/huggingface/hub'/('models--timm--'+BACKBONE)/'snapshots'/REVISION/'model.safetensors'
 if not source.is_file():raise FileNotFoundError('Exact cached offline source weights unavailable')
 out.mkdir(parents=True);metadata={'arguments':vars(args),'backbone':BACKBONE,'revision':REVISION,'source_weights':str(source),'adaptation_ids':ids,'adaptation_objects':512,'labels_used_for_subset_stratification':True,'reconstruction_uses_labels':False,'objective_uses_labels':args.variant=='supervised','source_screen_manifest':manifest,'smoke_only':bool(args.smoke_steps),'trained':False,'image_size':224,'mean':IMAGENET_MEAN,'std':IMAGENET_STD,'description':'Train-fold-only normal reconstruction, not clean/denoising/quality supervision; masked tokens replaced before all attention; optional same-budget supervised control.'}
 (out/'manifest.json').write_text(json.dumps(metadata,indent=2))
 if args.prepare_only:print('PREPARED512',out,flush=True);return
 device=torch.device(args.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
 backbone=timm.create_model(BACKBONE,pretrained=True,num_classes=0,img_size=224,pretrained_cfg_overlay={'hf_hub_id':f'timm/{BACKBONE}@{REVISION}'})
 model=DomainLearner(backbone,early_blocks=args.early_blocks,checkpointing=True,variant=args.variant).to(device)
 optimizer=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},{'params':[p for n,p in model.named_parameters() if not n.startswith('backbone.')],'lr':1e-4}],weight_decay=.01)
 steps=args.smoke_steps or args.steps;scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps)
 loader=DataLoader(NormalRows(ids,labels),batch_size=args.batch_size,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(args.seed));iterator=iter(loader);mask_generator=torch.Generator().manual_seed(args.seed+1)
 mean=torch.tensor(IMAGENET_MEAN,device=device)[None,:,None,None];std=torch.tensor(IMAGENET_STD,device=device)[None,:,None,None]
 support=labels.loc[ids,TARGET_COLUMNS].sum().to_numpy(np.float32);pw=torch.from_numpy(np.sqrt((len(ids)-support)/np.maximum(support,1)).clip(.75,6)).to(device)
 scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda',init_scale=1024);history=[];start=time.monotonic()
 tracked=model.backbone.patch_embed.proj.weight;before=tracked.detach().clone();early=next(model.backbone.blocks[0].parameters());early_before=early.detach().clone();last=next(model.backbone.blocks[-1].parameters());last_before=last.detach().clone()
 for step in range(steps):
  try:rgb,fg,y=next(iterator)
  except StopIteration:iterator=iter(loader);rgb,fg,y=next(iterator)
  rgb=rgb.to(device);fg=fg.to(device);y=y.to(device);images=(rgb-mean)/std;model.train();optimizer.zero_grad(set_to_none=True)
  occupancy=patchify(fg,14).mean((2,3));mask=sample_patch_mask(occupancy,args.mask_ratio,mask_generator)
  with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
   if args.variant=='masked':prediction=model(images,mask);loss,details=reconstruction_loss(prediction.float(),rgb,fg,mask,14)
   else:loss=torch.nn.functional.binary_cross_entropy_with_logits(model(images).float(),y,pos_weight=pw);details={}
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
  scaler.scale(loss).backward();scaler.unscale_(optimizer)
  if tracked.grad is None or not torch.isfinite(tracked.grad).all() or tracked.grad.abs().sum()==0:raise FloatingPointError('Missing/nonfinite/zero patch projection gradient')
  torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();scheduler.step()
  record={'step':step+1,'loss':float(loss.detach()),**{k:float(v.detach()) for k,v in details.items()},'seconds':time.monotonic()-start};history.append(record)
  if (step+1)%50==0 or step+1==steps:print(json.dumps(record),flush=True)
 if torch.equal(before,tracked.detach()):raise RuntimeError('Patch projection did not update')
 if torch.equal(early_before,early.detach()):raise RuntimeError('First block did not update')
 if not torch.equal(last_before,last.detach()):raise RuntimeError('Frozen last block unexpectedly changed')
 metadata.update(trained=True,completed_steps=steps,seconds=time.monotonic()-start,patch_update_max=float((tracked.detach()-before).abs().max()),early_update_max=float((early.detach()-early_before).abs().max()),frozen_last_block_unchanged=True,peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,reserved_bytes=torch.cuda.max_memory_reserved() if device.type=='cuda' else None)
 if not args.smoke_steps:torch.save({'backbone':model.backbone.state_dict(),'metadata':metadata},out/'backbone.pt')
 (out/'manifest.json').write_text(json.dumps(metadata,indent=2));(out/'history.json').write_text(json.dumps(history,indent=2));print(json.dumps({k:metadata[k] for k in ['trained','completed_steps','seconds','patch_update_max','early_update_max','frozen_last_block_unchanged','peak_bytes','reserved_bytes','smoke_only']}),flush=True)
if __name__=='__main__':main()
