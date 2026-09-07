"""Pinned download, CPU weight identity gate, and label-free text prototype cache."""
import argparse,hashlib,json,sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--mode',choices=['identity','download','gate'],required=True);args=ap.parse_args();c=json.loads(Path(args.config).read_text());out=Path(c['output']);out.mkdir(exist_ok=True,parents=True);start=time.monotonic()
 def save(n,d):(out/n).write_text(json.dumps(d,indent=2)+'\n')
 if args.mode in ['identity','download']:
  import requests,numpy as np
  base=f"https://huggingface.co/{c['model']}/resolve/{c['revision']}/"
  if args.mode=='identity':
   from safetensors import safe_open
   def fetch(a,b):
    with requests.get(base+'model.safetensors',headers={'Range':f'bytes={a}-{b}'},timeout=(15,45),stream=True) as r:
     if r.status_code!=206:raise RuntimeError('Server did not honor safe bounded Range')
     data=r.raw.read(b-a+2)
     if len(data)!=b-a+1:raise ValueError('Unexpected range length')
     return data
   length=int.from_bytes(fetch(0,7),'little');assert length<2000000;header=json.loads(fetch(8,7+length));pairs={'vision_model.embeddings.patch_embedding.bias':'patch_embed.proj.bias','vision_model.encoder.layers.0.layer_norm1.weight':'blocks.0.norm1.weight','vision_model.encoder.layers.0.layer_norm1.bias':'blocks.0.norm1.bias','vision_model.post_layernorm.weight':'norm.weight','vision_model.head.layernorm.weight':'attn_pool.norm.weight'}
   local=Path('/home/lockr/.cache/huggingface/hub/models--timm--vit_so400m_patch16_siglip_384.v2_webli/snapshots/5269a45a3c4b03a8efae511eac9bcacdf4bf55e9/model.safetensors');rows=[]
   with safe_open(local,framework='pt') as f:
    for remote,key in pairs.items():
     h=header[remote];a,b=h['data_offsets'];raw=fetch(8+length+a,8+length+b-1);v=np.frombuffer(raw,dtype={'F32':'<f4','F16':'<f2'}[h['dtype']]).reshape(h['shape']);ref=f.get_tensor(key).float().numpy();rows.append({'remote':remote,'local':key,'exact_equal':bool(np.array_equal(v,ref)),'max_abs':float(np.abs(v-ref).max()),'remote_raw_sha256':hashlib.sha256(raw).hexdigest()})
   passed=all(x['exact_equal'] for x in rows);save('weight_identity.json',{'passed':passed,'pairs':rows,'revision':c['revision'],'header_sha256':hashlib.sha256(json.dumps(header,sort_keys=True).encode()).hexdigest(),'GPU':False});print(json.dumps({'identity_passed':passed,'pairs':rows}),flush=True)
   if not passed:raise RuntimeError('Tower mismatch; no download')
   return
  if not json.loads((out/'weight_identity.json').read_text())['passed']:raise RuntimeError('CPUidentitygate required')
  root=Path(c['weights']);root.mkdir(parents=True,exist_ok=True);metadata=requests.get(f"https://huggingface.co/api/models/{c['model']}/revision/{c['revision']}",params={'blobs':'true'},timeout=30).json();files=[x for x in metadata['siblings'] if x['rfilename'] in ['model.safetensors','config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json']];records=[]
  for f in files:
   dest=root/f['rfilename'];expected=f.get('lfs',{}).get('sha256')
   if dest.exists():
    if dest.stat().st_size!=f['size'] or (expected and sha(dest)!=expected):raise ValueError('Existingweight mismatch')
   else:
    temp=dest.with_suffix(dest.suffix+'.part')
    with requests.get(base+f['rfilename'],stream=True,timeout=(15,90)) as response:
     response.raise_for_status()
     with temp.open('wb') as target:
      for chunk in response.iter_content(4*1024**2):target.write(chunk)
    if temp.stat().st_size!=f['size'] or (expected and sha(temp)!=expected):raise ValueError('Download integrity failed')
    temp.replace(dest)
   records.append({'file':f['rfilename'],'bytes':dest.stat().st_size,'sha256':sha(dest)});print('verified',f['rfilename'],dest.stat().st_size,flush=True)
  save('download.json',{'model':c['model'],'revision':c['revision'],'files':records,'seconds':time.monotonic()-start});return
 import numpy as np,pandas as pd,torch
 from transformers import SiglipModel,AutoTokenizer
 from PIL import Image
 from scripts.finetune_dinov2 import cache_transform
 from src.data import split_six_views
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(c['cuda_memory_fraction']);torch.manual_seed(c['seed'])
 cache=Path(c['cache'])
 if cache.exists():raise FileExistsError('Fresh cache required')
 if not json.loads((out/'weight_identity.json').read_text())['passed']:raise RuntimeError('CPUidentitygate required')
 m=json.loads(Path(c['manifest']).read_text());ids=sum([m['parts'][s]['ids'] for s in ['train','calibration','screen']],[]);assert len(ids)==3074 and len(set(ids))==3074
 ic=Path(c['image_cache']);cc=json.loads((ic/'config.json').read_text());assert cc['size']==384 and cc['mean']==cc['std']==[.5]*3
 ci=pd.read_csv(ic/'train_ids.csv').item_id;assert ci.is_unique;pos=pd.Index(ci).get_indexer(ids);assert pos.min()>=0;v=np.array(np.load(ic/'train.npy',mmap_mode='r')[pos,:,:1152],np.float32);v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
 model=SiglipModel.from_pretrained(c['weights'],local_files_only=True,torch_dtype=torch.float16).cuda().eval();model.requires_grad_(False);transform=cache_transform(cc,normal_flip=False);cos=[]
 with torch.inference_mode():
  for i,item in enumerate(ids[:16]):
   with Image.open(Path('data/AIC_data/train')/(item+'.png')) as image:batch=torch.stack([transform(t) for t in split_six_views(image.convert('RGB'))]).cuda().half()
   emb=model.get_image_features(pixel_values=batch).float();emb=torch.nn.functional.normalize(emb,dim=-1);cos.extend((emb.cpu().numpy()*v[i]).sum(-1).tolist())
  passed=min(cos)>=c['alignment_min_cosine'];save('alignment.json',{'passed':passed,'cosines':cos,'minimum':min(cos),'threshold':c['alignment_min_cosine'],'rows':16,'seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(),'script_sha256':sha(__file__)})
  if not passed:raise RuntimeError('Alignment gate failed; stop without changing threshold')
  prompts=json.loads(Path(c['prompts']).read_text());assert len(prompts)==44;tokenizer=AutoTokenizer.from_pretrained(c['weights'],local_files_only=True);inputs=tokenizer([x['text'] for x in prompts],padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda');t=model.get_text_features(**inputs).float();t=torch.nn.functional.normalize(t,dim=-1).cpu().numpy()
 rng=np.random.default_rng(c['seed']);random=rng.standard_normal(t.shape).astype(np.float32);random/=np.linalg.norm(random,axis=-1,keepdims=True)
 if time.monotonic()-start>c['deadline_seconds']:raise TimeoutError('Deadline')
 cache.mkdir();np.save(cache/'semantic.npy',np.einsum('nvd,kd->nvk',v,t).astype(np.float32));np.save(cache/'random.npy',np.einsum('nvd,kd->nvk',v,random).astype(np.float32));np.save(cache/'text.npy',t);np.save(cache/'random_directions.npy',random);pd.DataFrame({'item_id':ids}).to_csv(cache/'ids.csv',index=False);result={'rows':3074,'shape':[3074,6,44],'labels_read':False,'seconds':time.monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(),'prompt_sha256':sha(c['prompts']),'script_sha256':sha(__file__),'revision':c['revision'],'alignment_min_cosine':min(cos)};(cache/'complete.json').write_text(json.dumps(result,indent=2));save('results.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
