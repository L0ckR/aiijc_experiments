"""Offline-only bounded SigLIP spatial cache. No new weights or target fitting."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from torchvision.transforms import InterpolationMode,v2
from src.data import split_six_views
from src.single19_dense import pool_spatial_tokens
from src.pretrained_policy import require_open_weights
from scripts.extract_dinov2_views import view_descriptor

@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int);ap.add_argument('--base-cache',default='data/siglip2_so400m384');ap.add_argument('--manifest',default='reports/siglip_quality_rank_control/manifest.json');args=ap.parse_args()
 torch.set_num_threads(3);torch.manual_seed(42)
 out=Path(args.output)
 if out.exists():raise FileExistsError('Fresh cache required')
 base=Path(args.base_cache);cfg=json.loads((base/'config.json').read_text());backbone=cfg['backbone'];require_open_weights(backbone)
 manifest=json.loads(Path(args.manifest).read_text());ids=sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])
 if len(ids)!=len(set(ids)):raise ValueError('Overlapping manifest IDs')
 labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str})
 if not set(ids).issubset(labels.item_id):raise ValueError('Nontraining IDs')
 folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').fold
 if (folds.loc[ids]==0).any():raise ValueError('Fold0 must remain excluded')
 all_ids=ids;ids=ids[:args.limit] if args.limit else ids
 base_ids=pd.read_csv(base/'train_ids.csv',dtype={'item_id':str}).item_id
 if not base_ids.is_unique:raise ValueError('Duplicate base IDs')
 positions=pd.Index(base_ids).get_indexer(ids)
 if (positions<0).any():raise ValueError('Missing base IDs')
 raw=np.load(base/'train.npy',mmap_mode='r')
 if raw.shape[1:]!=(6,2304):raise ValueError('Unexpected SigLIP descriptor')
 # Exact already-cached snapshot, offline mode enforced by invocation.
 revision='5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'
 if not torch.cuda.is_available():raise RuntimeError('CUDA extraction requested')
 torch.cuda.set_per_process_memory_fraction(2.5*2**30/torch.cuda.get_device_properties(0).total_memory)
 model=timm.create_model(backbone,pretrained=True,num_classes=0,img_size=cfg['size'],pretrained_cfg_overlay={'hf_hub_id':f'timm/{backbone}@{revision}'}).half().cuda().eval();model.requires_grad_(False)
 transform=v2.Compose([v2.ToImage(),v2.Resize((cfg['size'],cfg['size']),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.ToDtype(torch.float32,scale=True),v2.Normalize(cfg['mean'],cfg['std'])])
 out.mkdir(parents=True);shape=(len(ids),6,64,1152)
 spatial=np.lib.format.open_memmap(out/'spatial.npy',mode='w+',dtype=np.float16,shape=shape)
 occupancy=np.lib.format.open_memmap(out/'occupancy.npy',mode='w+',dtype=np.float16,shape=shape[:3])
 global_features=np.lib.format.open_memmap(out/'global.npy',mode='w+',dtype=np.float16,shape=(len(ids),6,2304))
 global_features[:]=raw[positions];global_features.flush();start=time.monotonic();diff=[]
 for i,item in enumerate(ids):
  with Image.open(Path('data/AIC_data/train')/(item+'.png')) as sheet:views=split_six_views(sheet.convert('RGB'))
  for j,view in enumerate(views):
   a=np.array(view);mask=torch.from_numpy((a<245).any(-1).astype(np.float32))[None,None].cuda()
   image=transform(view)[None].half().cuda();tokens=model.forward_features(image)
   if tokens.shape[1:]!=(576,1152) or model.num_prefix_tokens!=0:raise ValueError('Unexpected SigLIP token layout')
   pooled,mass=pool_spatial_tokens(tokens,mask,8)
   spatial[i,j]=pooled[0].half().cpu().numpy();occupancy[i,j]=mass[0].half().cpu().numpy()
   if i<2:
    actual=view_descriptor(model,tokens).float().cpu().numpy()[0];reference=np.array(raw[positions[i],j],dtype=np.float32)
    diff.append({'max_abs':float(np.abs(actual-reference).max()),'mean_abs':float(np.abs(actual-reference).mean()),'cosine':float(np.dot(actual,reference)/(np.linalg.norm(actual)*np.linalg.norm(reference)))})
  if (i+1)%100==0 or i+1==len(ids):print(json.dumps({'rows':i+1,'total':len(ids),'seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.max_memory_reserved()}),flush=True)
 spatial.flush();occupancy.flush()
 pd.DataFrame({'item_id':ids}).to_csv(out/'ids.csv',index=False)
 result={'rows':len(ids),'shape':list(shape),'complete_fixed_screen':len(ids)==len(all_ids),'base_cache':str(base),'manifest':args.manifest,'backbone':backbone,'revision':revision,'no_labels_used_for_features':True,'global_exact_copy':True,'half_encoder_global_probe':diff,'peak_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.monotonic()-start,'description':'8x8 foreground-weighted spatial patch pools in raster order, occupancy before RGB normalization; exact existing global descriptors retained'}
 (out/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
