"""Label-blind component-content resource: matched visibility-weighted whole/part tokens."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd,torch,timm
from PIL import Image
from src.data import split_six_views
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from src.precision_contract import apply_precision_contract,training_precision_contract

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def matched_tokens(whole,groups,occupancy,slot_valid):
 whole=np.asarray(whole,np.float32);groups=np.asarray(groups,np.float32);occ=np.asarray(occupancy,np.float64)
 assert whole.shape==(6,1536) and groups.shape==(9,6,1536) and occ.shape==(9,6)
 assert np.isfinite(whole).all() and np.isfinite(groups).all() and np.isfinite(occ).all() and (occ>=0).all()
 valid=np.asarray(slot_valid,bool)&(occ.sum(1)>0);weights=np.divide(occ,occ.sum(1,keepdims=True),out=np.zeros_like(occ),where=occ.sum(1,keepdims=True)>0);weights[~valid]=0
 # Both branches have precisely the same weights and empty-slot mask.
 control=np.einsum('gv,vd->gd',weights,whole).astype(np.float32);candidate=np.einsum('gv,gvd->gd',weights,groups).astype(np.float32)
 assert (control[~valid]==0).all() and (candidate[~valid]==0).all()
 return control,candidate,weights.astype(np.float32),valid

def run(c):
 out=Path(c['output']);assert not out.exists(),'Fresh output required'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert len(c['sample_ids'])==16 and c['size']==336 and c['batch_views']==6
 torch.set_num_threads(2);torch.manual_seed(c['seed']);apply_precision_contract(training_precision_contract());device=torch.device('cuda');assert torch.cuda.is_available()
 model=timm.create_model(c['recipe']['backbone'],pretrained=False,num_classes=0,img_size=336);load_external(model,c['recipe']);model=model.to(device).eval().requires_grad_(False);assert model.num_prefix_tokens==1 and model.num_features==768
 tf=cache_transform(json.loads(Path(c['cache_config']).read_text()));cache_ids=pd.read_csv(Path(c['cache'])/'train_ids.csv',dtype=str).item_id.tolist();assert len(cache_ids)==len(set(cache_ids));pos={x:i for i,x in enumerate(cache_ids)};cached=np.load(Path(c['cache'])/'train.npy',mmap_mode='r')
 out.mkdir(parents=True);torch.cuda.reset_peak_memory_stats();start=time.monotonic();records=[];items=[]
 @torch.inference_mode()
 def encode(images):
  assert images.dtype==np.uint8 and images.ndim==4 and images.shape[-1]==3
  chunks=[]
  for lo in range(0,len(images),6):
   x=torch.stack([tf(Image.fromarray(a)) for a in images[lo:lo+6]]).cuda()
   with torch.amp.autocast('cuda'):
    token=model.forward_features(x);d=torch.cat([token[:,0],token[:,1:].mean(1)],1)
   chunks.append(d.to(torch.float16).cpu().numpy())
  return np.concatenate(chunks).astype(np.float32)
 for item in c['sample_ids']:
  tick=time.monotonic()
  with np.load(Path(c['renders'])/(item+'.npz'),allow_pickle=False) as z:
   assert str(z['item_id'].item())==item;whole=z['whole_images'];own=z['own_sphere_group_images'];masks=z['own_sphere_group_masks'];k=len(own)
   assert whole.shape==(6,224,224,3) and own.shape==(k,6,224,224,3) and masks.shape==(k,6,224,224) and masks.dtype==bool and 1<=k<=9
   relation={key:z[key].copy() for key in ('slot_centroid','slot_area_fraction','slot_size','slot_valid')};assert relation['slot_valid'].shape==(9,)
  wf=encode(whole);repeat=encode(whole);err=float(np.abs(wf-repeat).max());assert err<=c['repeat_atol'],('Nativewhole replay',item,err)
  with Image.open(Path(c['image_root'])/(item+'.png')) as im:org=encode(np.stack([np.asarray(v.convert('RGB')) for v in split_six_views(im.convert('RGB'))]))
  reference=np.array(cached[pos[item]],np.float32);assert reference.shape==(6,1536);cos=(org*reference).sum(1)/(np.linalg.norm(org,axis=1)*np.linalg.norm(reference,axis=1));assert np.isfinite(cos).all() and (cos>=c['organizer_cache_min_cosine']).all(),('Organizercache alignment',item,cos.tolist())
  occ=np.zeros((9,6),np.float64);occ[:k]=masks.mean(axis=(-1,-2));gf=np.zeros((9,6,1536),np.float32)
  # Only foreground-visible component views are encoded; empty views contribute no descriptor.
  for group in range(k):
   if not (occ[group]>0).any():continue
   visible=occ[group]>0;desc=encode(own[group][visible]);gf[group,visible]=desc
  control,candidate,weights,valid=matched_tokens(wf,gf,occ,relation['slot_valid']);assert np.isfinite(control).all() and np.isfinite(candidate).all()
  items.append(dict(item_id=np.asarray(item),organizer_features=reference.astype(np.float16),whole_features=wf.astype(np.float16),group_view_features=gf.astype(np.float16),control_tokens=control,candidate_tokens=candidate,visibility_weight=weights,occupancy=occ.astype(np.float32),visual_valid=valid,**relation))
  np.savez_compressed(out/(item+'.npz'),**items[-1]);peak=torch.cuda.max_memory_allocated();assert peak<=c['max_vram_bytes'],'GPU resource cap'
  rec={'item_id':item,'groups':k,'visual_groups':int(valid.sum()),'all6empty_groups':int((relation['slot_valid']&~valid).sum()),'empty_group_views':int((occ[:k]==0).sum()),'whole_repeat_max_abs':err,'organizer_cache_min_cosine':float(cos.min()),'organizer_cache_max_abs':float(np.abs(org-reference).max()),'organizer_cache_max_norm_diff':float(np.abs(np.linalg.norm(org,axis=1)-np.linalg.norm(reference,axis=1)).max()),'fresh_descriptor_dtype':'float16_then_float32','cached_dtype':str(cached.dtype),'seconds':time.monotonic()-tick,'artifact_sha256':sha(out/(item+'.npz'))};records.append(rec);print(json.dumps(rec),flush=True);(out/'progress.json').write_text(json.dumps({'rows':len(records),'seconds':time.monotonic()-start},indent=2));assert time.monotonic()-start<=c['deadline_seconds'],'Resource deadline'
 result={'status':'passed','rows':16,'labels_read':False,'fit_performed':False,'records':records,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision_contract':training_precision_contract(),'input_sha256':c['input_sha256'],'descriptor':'frozen last CLS+meanpatch1536, quantizefloat16 as originalcache','paired_difference':'Nativewhole weighted by same own-group visibility vs actual own-group weighted descriptors; originalRGBcache and relationmetadata identical; no empty-view averaging'}
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 if Path(c['output']).exists():raise RuntimeError('Fresh resource output required')
 try:run(c)
 except BaseException as e:
  Path(c['output']).mkdir(parents=True,exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
