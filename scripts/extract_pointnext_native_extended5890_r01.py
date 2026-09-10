"""Pinned native PointNeXt batch1 stream. Fresh output only; no labels or training."""
import argparse,hashlib,json,os,time,traceback,csv
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write_json(p,d):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);report=Path(c['report'])
 for name in ['failure.json','results.json','progress.json','known16_replay.json']:
  if (report/name).exists():raise RuntimeError('Existing runtime evidence: '+name)
 if out.exists() and any(out.iterdir()):raise RuntimeError('Nonempty output; resume requires a separate version')
 out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 try:
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  for p,h in json.loads(Path(c['native_manifest']).read_text()).items():assert sha(p)==h,p
  for p,h in c['converter_sha256'].items():assert sha(p)==h,p
  import numpy as np,pandas as pd
  import torch,torch_cluster,torch_pointcloud as tp
  from safetensors.torch import load_file
  torch.set_num_threads(2);torch.manual_seed(c['seed']);assert torch.__version__=='2.1.0+cu118'
  manifest=json.loads(Path(c['manifest']).read_text());known=sum([manifest['parts'][k]['ids'] for k in ['train','calibration','screen']],[]);assert len(known)==len(set(known))==3074
  allids=pd.read_csv(c['canonical_train'],usecols=['item_id'],dtype=str).item_id.tolist();assert len(allids)==len(set(allids))==8964
  ids=[x for x in allids if x not in set(known)];assert len(ids)==5890 and ids==c['target_ids']
  assert c['new_complete_sha256'] is not None,'Unpinned new point completion'
  assert sha(c['new_complete'])==c['new_complete_sha256']
  meta=json.loads(Path(c['new_complete']).read_text());assert meta['complete'] and meta['status']=='completed' and meta['known16_exact'] is True
  assert meta['ids']==ids and meta['config_sha256']==c['new_points_config_sha256'] and meta['source_sha256']==c['new_points_source_sha256']
  assert meta['sampler_sha256']==c['sampler_sha256'];assert meta['shape']==[5890,6,10000] and meta['dtype']=='float32'
  newfile=Path(c['new_complete']).parent/'points.npy';assert sha(newfile)==meta['points_sha256']
  old=json.loads(Path(c['point_complete']).read_text());assert old['complete'] and old['ids']==known
  arr=np.load(newfile,mmap_mode='r');oldarr=np.load(Path(c['point_complete']).parent/'points.npy',mmap_mode='r');rowhash={}
  def prepare(item):
   if item in known:
    row=np.array(oldarr[known.index(item)],copy=True);expected=old['point_row_sha256'][item]
   else:
    row=np.array(arr[ids.index(item)],copy=True);expected=meta['point_row_sha256'][item]
   h=hashlib.sha256(row.tobytes()).hexdigest();assert h==expected,item;rowhash[item]=h
   xyz=torch.tensor(row[:3].T.copy());b=torch.zeros(len(xyz),dtype=torch.long);idx=torch_cluster.fps(xyz,b,ratio=1024/len(xyz),random_start=False);assert len(idx)==1024
   return xyz[idx]
  assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(c['cap_gib']*2**30/torch.cuda.get_device_properties(0).total_memory)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  model=tp.create_model(c['model'],task='classification',pretrained=False).eval();state=load_file(c['weight']);assert len(state)==96;model.load_state_dict(state,strict=True);model.cuda()
  def encode(points):
   torch.manual_seed(c['seed']);x=torch.cat(points).cuda();batch=torch.arange(len(points),device='cuda').repeat_interleave(1024)
   with torch.no_grad():
    z,p,b,inter=model.forward_features(x,x,batch,return_intermediates=True);g=model.forward_head(z,p,b,pre_logits=True)
   stages=[(v.x,v.pos,v.batch) for v in reversed(inter)]+[(z,p,b)]
   outputs=[]
   for j in range(len(points)):
    d={'global':g[j].cpu().numpy()}
    for k,(v,q,bi) in enumerate(stages):
     d['stage%d_features'%k]=v[bi==j].cpu().numpy();d['stage%d_positions'%k]=q[bi==j].cpu().numpy()
    for v in d.values():assert np.isfinite(v).all()
    assert np.linalg.norm(d['global'])>0
    d['local']=d['stage%d_features'%(len(stages)-1)];d['positions']=d['stage%d_positions'%(len(stages)-1)]
    d['mask']=np.ones(len(d['local']),dtype=bool);d['stage_mean']=d['local'].mean(axis=0);d['pooled_stage_control']=np.broadcast_to(d['stage_mean'],d['local'].shape).copy()
    outputs.append(d)
   return outputs
  encode([prepare(known[0]),prepare(known[1])]);torch.cuda.synchronize()
  parity=[]
  for item in known[:16]:
   one=encode([prepare(item)])[0]
   with np.load(Path(c['resource_output'])/(item+'.npz'),allow_pickle=False) as ref:
    assert str(ref['item_id'])==item
    diffs={}
    for k,v in one.items():
     assert v.dtype==ref[k].dtype and v.shape==ref[k].shape
     diffs[k]=float(np.max(np.abs(v.astype(float)-ref[k].astype(float))));assert np.array_equal(v,ref[k]),(item,k,diffs[k])
    parity.append({'item_id':item,'maxabs':diffs})
  write_json(report/'known16_replay.json',{'status':'passed','exact':True,'rows':parity});print('Known16 exact PASS',flush=True)
  rowhash={}
  specs={'local':((5890,64,1024),'float32'),'positions':((5890,64,3),'float32'),'mask':((5890,64),'bool'),'global':((5890,1024),'float32')}
  maps={k:np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype=dtype,shape=shape) for k,(shape,dtype) in specs.items()}
  with open(out/'ids.csv','w',newline='') as f:
   writer=csv.writer(f);writer.writerow(['item_id']);writer.writerows([[x] for x in ids])
  records=[]
  for i,item in enumerate(ids):
   t=time.monotonic();one=encode([prepare(item)])[0]
   for k,mm in maps.items():
    v=one[k];assert v.dtype==mm.dtype and v.shape==mm.shape[1:];assert np.isfinite(v).all();mm[i]=v
   records.append({'item_id':item,'seconds':time.monotonic()-t,'local_norm':float(np.linalg.norm(one['local'])),'global_norm':float(np.linalg.norm(one['global']))})
   assert records[-1]['local_norm']>0 and records[-1]['global_norm']>0
   assert torch.cuda.max_memory_allocated()/2**30<=c['cap_gib']
   assert time.monotonic()-start<c['deadline_seconds']
   if (i+1)%32==0 or i==5889:
    for mm in maps.values():mm.flush()
    progress={'pid':os.getpid(),'rows':i+1,'total':5890,'seconds':time.monotonic()-start};write_json(report/'progress.json',progress);print(json.dumps(progress),flush=True)
  for mm in maps.values():mm.flush()
  assert len(rowhash)==5890
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  for p,h in c['converter_sha256'].items():assert sha(p)==h,p
  assert sha(c['new_complete'])==c['new_complete_sha256'];assert sha(newfile)==meta['points_sha256']
  import resource
  result={'status':'completed','complete':True,'rows':5890,'labels_read':False,'pid':os.getpid(),'seconds':time.monotonic()-start,'known16_exact':True,'point_row_sha256':rowhash,'row_diagnostics':records,'shape':{k:list(v.shape) for k,v in maps.items()},'dtype':{k:str(v.dtype) for k,v in maps.items()},'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision':'FP32 TF32off batch1','source_sha256':c['input_sha256'],'new_points_complete_sha256':c['new_complete_sha256'],'new_points_sha256':meta['points_sha256'],'config_sha256':sha(a.config),'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}}
  write_json(report/'results.json',result);write_json(out/'complete.json',result)
 except BaseException as e:
  write_json(report/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
