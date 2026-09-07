#!/usr/bin/env python3
"""Strict offline/resumable frozen DINOv2-L extraction from native 6/12-view caches."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import numpy as np,pandas as pd,torch,timm
from torchvision.transforms import v2,InterpolationMode
sys.path.insert(0,str(Path.cwd()))
from src.data import IMAGENET_MEAN,IMAGENET_STD
from scripts.extract_dinov2_views import encode_view_chunks
from src.pretrained_policy import require_open_weights

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());render=Path(c['render_cache']);out=Path(c['output']);views=int(c['views']);torch.set_num_threads(2);torch.set_num_interop_threads(1)
 if views not in (6,12) or c['backbone']!='vit_large_patch14_reg4_dinov2.lvd142m':raise ValueError('fixed DINO-L and 6/12 view protocol required')
 complete=render/'complete.json';r=json.loads(complete.read_text());ids=list(map(str,r['ids']))
 if len(ids)!=(int(c.get('expected_rows',len(ids)))) or len(ids)!=len(set(ids)):raise ValueError('render IDs invalid')
 if sha(complete)!=c['render_complete_sha256']:raise ValueError('render complete differs from pinned config')
 invariant={'config_sha256':sha(a.config),'render_complete_sha256':sha(complete),'source_sha256':sha(__file__),'descriptor_source_sha256':sha('scripts/extract_dinov2_views.py'),'ids':ids,'views':views,'backbone':c['backbone'],'pretrained_revision':c['pretrained_revision'],'shape':[len(ids),views,2048]}
 out.mkdir(parents=True,exist_ok=True);progress=out/'progress.json';feat_path=out/'features.npy';done_path=out/'done.npy'
 if (out/'complete.json').exists():raise FileExistsError('Feature extraction already completed')
 if progress.exists():
  old=json.loads(progress.read_text());
  if {k:old[k] for k in invariant}!=invariant:raise ValueError('resume source/cache contract changed')
 else:
  pd.DataFrame({'item_id':ids}).to_csv(out/'ids.csv',index=False);np.lib.format.open_memmap(feat_path,mode='w+',dtype=np.float16,shape=tuple(invariant['shape'])).flush();np.save(done_path,np.zeros(len(ids),np.uint8));progress.write_text(json.dumps({**invariant,'status':'running','done':0},indent=2)+'\n')
 done=np.load(done_path,mmap_mode='r+');feature=np.load(feat_path,mmap_mode='r+');require_open_weights(c['backbone']);device=torch.device(c.get('device','cuda'))
 if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('registered extractor requires CUDA')
 # Offline mode makes a missing local checkpoint fail before rendering any new rows.
 model=timm.create_model(c['backbone'],pretrained=True,num_classes=0,img_size=int(c['size']),pretrained_cfg_overlay={'hf_hub_id':f"timm/{c['backbone']}@{c['pretrained_revision']}"}).to(device).eval();mean=model.pretrained_cfg.get('mean',IMAGENET_MEAN);std=model.pretrained_cfg.get('std',IMAGENET_STD);tf=v2.Compose([v2.ToImage(),v2.Resize((c['size'],c['size']),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean,std)])
 model.requires_grad_(False);torch.cuda.reset_peak_memory_stats()
 start=time.monotonic()
 for i,item in enumerate(ids):
  if done[i]:continue
  with np.load(render/(item+'.npz'),allow_pickle=False) as z:
   if str(z['item_id'].item())!=item or z['images'].shape!=(12,c['render_size'],c['render_size'],3):raise ValueError(f'{item}: render cache mismatch')
   image=z['images'][:views]
  x=torch.stack([tf(v) for v in image]).to(device)
  with torch.inference_mode(),torch.amp.autocast('cuda'):d=encode_view_chunks(model,x)
  if d.shape!=(views,2048) or not torch.isfinite(d).all():raise ValueError(f'{item}: invalid descriptor')
  feature[i]=d.float().cpu().numpy();feature.flush();done[i]=1;done.flush()
  if (i+1)%10==0:
   progress.write_text(json.dumps({**invariant,'status':'running','done':int(done.sum()),'elapsed_seconds':time.monotonic()-start},indent=2)+'\n')
   print(json.dumps({'rows':int(done.sum()),'total':len(ids),'seconds':time.monotonic()-start}),flush=True)
 if not done.all():raise RuntimeError('incomplete extraction')
 progress.write_text(json.dumps({**invariant,'status':'completed','done':int(done.sum()),'elapsed_seconds':time.monotonic()-start,'peak_cuda_bytes':int(torch.cuda.max_memory_allocated())},indent=2)+'\n');(out/'complete.json').write_text(progress.read_text())
if __name__=='__main__':main()
