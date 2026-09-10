"""Resource-only ordered CPU transform prefetch; exact original GPU batch boundaries."""
import argparse,hashlib,json,resource,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from scripts.extract_component_embeddings_screen import component_descriptors
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from src.precision_contract import apply_precision_contract,training_precision_contract

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def batches(data):
 images=[np.repeat(data['whole_gray'][...,None],3,-1)]
 for g in range(9):
  visible=data['group_mask'][g].any((1,2))
  if visible.any():images.append(np.repeat(data['group_gray'][g,visible,...,None],3,-1))
 return images

def read_resource(c,item):
 path=Path(c['renders'])/(item+'.npz')
 with np.load(path,allow_pickle=False) as z:
  assert str(z['item_id'].item())==item;whole=z['whole_images'];own=z['own_sphere_group_images'];masks=z['own_sphere_group_masks'];k=len(own)
  assert whole.shape==(6,224,224,3) and own.shape==(k,6,224,224,3) and 1<=k<=9
  assert (whole==whole[...,:1]).all() and (own==own[...,:1]).all(),'Expected nativegray'
  d={key:z[key].copy() for key in ('slot_centroid','slot_size','slot_area_fraction','slot_valid')};d['slot_valid']=d['slot_valid'].astype(np.uint8);d['whole_gray']=whole[...,0].copy();d['group_gray']=np.zeros((9,6,224,224),np.uint8);d['group_gray'][:k]=own[...,0];d['group_mask']=np.zeros((9,6,224,224),np.uint8);d['group_mask'][:k]=masks;d['object_available']=np.asarray(bool(d['slot_valid'].any()),np.uint8)
 return d

def transform_batches(data,transform):
 plan=batches(data);return plan,[torch.stack([transform(Image.fromarray(im)) for im in images]) for images in plan]

def exact_compare(left,right):
 assert set(left)==set(right)
 for k in left:
  assert left[k].dtype==right[k].dtype,(k,'dtype');assert np.array_equal(left[k],right[k]),(k,'value')

def run(c):
 out=Path(c['output']);assert not out.exists(),'Fresh output required'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert len(c['ids'])==16 and c['threads']==4 and c['prefetch_items']==4 and c['rounds']==2
 assert torch.cuda.is_available()
 out.mkdir(parents=True);torch.set_num_threads(2);torch.manual_seed(42);apply_precision_contract(training_precision_contract());tf=cache_transform(json.loads(Path(c['cache_config']).read_text()));model=timm.create_model(c['recipe']['backbone'],pretrained=False,num_classes=0,img_size=336);load_external(model,c['recipe']);model=model.cuda().eval().requires_grad_(False);assert model.num_prefix_tokens==1 and model.num_features==768
 ids=pd.read_csv(Path(c['cache'])/'train_ids.csv',dtype=str).item_id.tolist();assert len(ids)==len(set(ids));pos={i:j for j,i in enumerate(ids)};cached=np.load(Path(c['cache'])/'train.npy',mmap_mode='r');assert cached.dtype==np.float16
 @torch.inference_mode()
 def tensor_encode(tensor):
  batch=tensor.cuda()
  with torch.amp.autocast('cuda'):
   feature=model.forward_features(batch);d=torch.cat([feature[:,0],feature[:,1:].mean(1)],1)
  return d.to(torch.float16).cpu().numpy().astype(np.float32)
 first=read_resource(c,c['ids'][0]);_,warm=transform_batches(first,tf)
 # Warm every batch-size shape occurring in fixed16 before either timing arm.
 sizes=sorted({len(x) for i in c['ids'] for x in batches(read_resource(c,i))})
 for n in sizes:tensor_encode(warm[0][:n])
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();records=[];reference={};wall=time.monotonic()
 def prepare(item):
  t=time.monotonic();d=read_resource(c,item);read_seconds=time.monotonic()-t;t=time.monotonic();plan,tensors=transform_batches(d,tf);return d,plan,tensors,read_seconds,time.monotonic()-t
 for round_index,order in enumerate((('sequential','prefetch4'),('prefetch4','sequential'))):
  for mode in order:
   started=time.monotonic();cpu_read=0.;cpu_transform=0.;gpu_seconds=0.;sequence=[];results={}
   pool=ThreadPoolExecutor(max_workers=4) if mode=='prefetch4' else None;pending={}
   if pool:
    for j in range(min(4,len(c['ids']))):pending[j]=pool.submit(prepare,c['ids'][j])
   try:
    for j,item in enumerate(c['ids']):
     if pool:
      data,plan,tensors,rs,ts=pending.pop(j).result()
      if j+4<len(c['ids']):pending[j+4]=pool.submit(prepare,c['ids'][j+4])
      cpu_read+=rs;cpu_transform+=ts
     else:
      tick=time.monotonic();data=read_resource(c,item);cpu_read+=time.monotonic()-tick;plan=batches(data);tensors=None
     cursor=0
     def encode(images):
      nonlocal cursor,cpu_transform,gpu_seconds
      assert np.array_equal(images,plan[cursor]),'Boundary/order/image mismatch';sequence.append([item,cursor,len(images)])
      if tensors is None:
       tick=time.monotonic();tensor=torch.stack([tf(Image.fromarray(im)) for im in images]);cpu_transform+=time.monotonic()-tick
      else:tensor=tensors[cursor]
      tick=time.monotonic();answer=tensor_encode(tensor);gpu_seconds+=time.monotonic()-tick;cursor+=1;return answer
     descriptor=component_descriptors(data,cached[pos[item]],encode);assert cursor==len(plan);results[item]=descriptor
     if item in reference:exact_compare(descriptor,reference[item])
     with np.load(Path(c['resource_features'])/(item+'.npz'),allow_pickle=False) as z:
      for key,value in descriptor.items():
       if key=='object_available':continue
       expected=z[key]
       if key=='slot_valid':expected=expected.astype(np.uint8)
       assert expected.dtype==value.dtype and np.array_equal(expected,value),('Originalresource parity',item,key)
    if not reference:reference=results;reference_sequence=sequence
    else:assert sequence==reference_sequence
   finally:
    if pool:pool.shutdown(wait=True,cancel_futures=True)
   torch.cuda.synchronize();rec={'round':round_index,'mode':mode,'wall_seconds':time.monotonic()-started,'cpu_read_seconds_sum':cpu_read,'cpu_transform_seconds_sum':cpu_transform,'gpu_transfer_forward_seconds':gpu_seconds,'batches':len(sequence),'views':sum(s[2] for s in sequence),'exact_descriptor_values_and_dtypes':True,'peak_rss_mib_process_cumulative':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'peak_cuda_bytes':torch.cuda.max_memory_allocated()};records.append(rec);print(json.dumps(rec),flush=True);(out/'partial_results.json').write_text(json.dumps(records,indent=2)+'\n');assert rec['peak_cuda_bytes']<=c['max_vram_bytes'];assert time.monotonic()-wall<=c['deadline_seconds'],'Resource deadline'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 r={'status':'passed','rows':16,'labels_read':False,'fit_performed':False,'records':records,'seconds':time.monotonic()-wall,'batch_sizes_warmed':sizes,'source_sha256':sha(__file__),'input_sha256':c['input_sha256'],'torch':torch.__version__,'device':torch.cuda.get_device_name(),'precision_contract':training_precision_contract(),'note':'Paired same16, AB/BA order, same loaded externalmodel; ordered4item transform prefetch only. CPU per-task timing sums overlap in threadedarm; peakRSS cumulative sharedprocess. slot_valid bool->uint8 is intentional fullschema serialization; allother descriptors dtypes/values exact.'};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 if Path(c['output']).exists():raise RuntimeError('Fresh resource output required')
 try:run(c)
 except BaseException as e:
  Path(c['output']).mkdir(parents=True,exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
