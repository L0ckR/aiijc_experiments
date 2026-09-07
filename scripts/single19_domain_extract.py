"""Create comparable original/adapted DINO-B224 caches from offline source weights."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from torchvision.transforms import v2,InterpolationMode
from src.single19_domain import BACKBONE,REVISION
from src.single19_dense import align_fixed_ids
from src.data import split_six_views,IMAGENET_MEAN,IMAGENET_STD
from scripts.extract_dinov2_views import view_descriptor

@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--checkpoint');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--limit',type=int);ap.add_argument('--gpu-memory-gib',type=float,default=3.5);ap.add_argument('--manifest',default='reports/siglip_quality_rank_control/manifest.json');args=ap.parse_args()
 if not 0<args.gpu_memory_gib<=3.5:raise ValueError('GPU cap must be in (0,3.5]GiB')
 torch.set_num_threads(3);torch.manual_seed(42);out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh cache required')
 manifest=json.loads(Path(args.manifest).read_text());parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']];ids=sum(parts,[]);align_fixed_ids(ids,parts)
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').fold
 if not np.all(folds.loc[parts[0]]==2) or not np.all(folds.loc[parts[1]+parts[2]]==1):raise ValueError('Wrong fixed split')
 meta=None;checkpoint=None
 if args.checkpoint:
  checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False);meta=checkpoint['metadata']
  if meta['smoke_only'] or not meta['trained'] or meta['image_size']!=224 or meta['revision']!=REVISION or meta['backbone']!=BACKBONE:raise ValueError('Unusable adaptation checkpoint')
  if len(meta['adaptation_ids'])!=512 or len(set(meta['adaptation_ids']))!=512 or not set(meta['adaptation_ids']).issubset(parts[0]):raise ValueError('Adaptation contaminated held-out data')
 device=torch.device(args.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
 source=Path.home()/'.cache/huggingface/hub'/('models--timm--'+BACKBONE)/'snapshots'/REVISION/'model.safetensors'
 if not source.is_file():raise FileNotFoundError('Exact cached source unavailable')
 model=timm.create_model(BACKBONE,pretrained=True,num_classes=0,img_size=224,pretrained_cfg_overlay={'hf_hub_id':f'timm/{BACKBONE}@{REVISION}'})
 if checkpoint:model.load_state_dict(checkpoint['backbone'],strict=True)
 model=model.to(device).eval();model.requires_grad_(False)
 full_ids=ids;ids=ids[:args.limit] if args.limit else ids;out.mkdir(parents=True)
 features=np.lib.format.open_memmap(out/'train.npy',mode='w+',dtype=np.float16,shape=(len(ids),6,1536))
 transform=v2.Compose([v2.ToImage(),v2.Resize((224,224),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.ToDtype(torch.float32,scale=True),v2.Normalize(IMAGENET_MEAN,IMAGENET_STD)])
 start=time.monotonic()
 for i,item in enumerate(ids):
  with Image.open(Path('data/AIC_data/train')/(item+'.png')) as sheet:views=split_six_views(sheet.convert('RGB'))
  for j,view in enumerate(views):
   image=transform(view)[None].to(device)
   with torch.amp.autocast('cuda',enabled=device.type=='cuda'):desc=view_descriptor(model,model.forward_features(image))
   if not torch.isfinite(desc).all() or desc.shape!=(1,1536):raise ValueError('Invalid descriptor')
   features[i,j]=desc[0].float().cpu().numpy()
  if (i+1)%100==0 or i+1==len(ids):print('PROGRESS',i+1,len(ids),round(time.monotonic()-start,2),flush=True)
 features.flush();pd.DataFrame({'item_id':ids}).to_csv(out/'train_ids.csv',index=False)
 config={'backbone':BACKBONE,'revision':REVISION,'size':224,'mean':IMAGENET_MEAN,'std':IMAGENET_STD,'encoder_weight_dtype':'float32','activation_dtype':'float16' if device.type=='cuda' else 'float32','cache_dtype':'float16','checkpoint':args.checkpoint,'adaptation_metadata':meta,'manifest':manifest,'descriptor':'CLS plus mean final patch tokens; six full-frame views; no crop/augmentation','complete_fixed_screen':len(ids)==len(full_ids)}
 (out/'config.json').write_text(json.dumps(config,indent=2));(out/'train_complete.json').write_text(json.dumps({'rows':len(ids),'shape':list(features.shape),'seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}))
if __name__=='__main__':main()
