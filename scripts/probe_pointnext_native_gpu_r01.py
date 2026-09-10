"""Label-blind native PointNeXt resource probe; never trains or downloads."""
import argparse, hashlib, json, os, time, traceback
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output'])
 if out.exists() and any(out.iterdir()):raise RuntimeError('Existing resource evidence; refusing overwrite')
 out.mkdir(parents=True,exist_ok=True)
 start=time.monotonic()
 try:
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  native=json.loads(Path(c['native_manifest']).read_text())
  for p,h in native.items():assert sha(p)==h,p
  import numpy as np
  import torch,torch_cluster,torch_scatter,torch_pointcloud as tp
  from safetensors.torch import load_file
  torch.set_num_threads(2);torch.manual_seed(c['seed'])
  assert torch.__version__=='2.1.0+cu118'
  for p,h in c['converter_sha256'].items():assert sha(p)==h,p
  manifest=json.loads(Path(c['manifest']).read_text());ids=c['ids'];assert ids==manifest['parts']['train']['ids'][:16]
  meta=json.loads(Path(c['point_complete']).read_text()); assert meta['complete'] and len(meta['ids'])==len(set(meta['ids']))
  arr=np.load(Path(c['point_complete']).parent/'points.npy',mmap_mode='r');prepared=[];rowhash={}
  for item in ids:
   i=meta['ids'].index(item);row=np.array(arr[i],copy=True);h=hashlib.sha256(row.tobytes()).hexdigest();assert h==meta['point_row_sha256'][item],item;rowhash[item]=h
   xyz=torch.tensor(row[:3].T.copy());b=torch.zeros(len(xyz),dtype=torch.long)
   idx=torch_cluster.fps(xyz,b,ratio=1024/len(xyz),random_start=False);idx2=torch_cluster.fps(xyz,b,ratio=1024/len(xyz),random_start=False)
   assert len(idx)==1024 and torch.equal(idx,idx2);prepared.append(xyz[idx])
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
  # Native tie/truncation semantics are measured, not assumed equivalent across devices.
  tie=torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,0]])
  semantics={}
  for device in ['cpu','cuda']:
   p=tie.to(device);b=torch.zeros(5,dtype=torch.long,device=device)
   f=torch_cluster.fps(p,b,ratio=.6,random_start=False);e=torch_cluster.radius(p,p,r=1.01,batch_x=b,batch_y=b,max_num_neighbors=3)
   assert torch.all(torch.linalg.vector_norm(p[e[0]]-p[e[1]],dim=1)<1.01001)
   dense=torch.zeros((65,3),device=device);dense[:,0]=torch.linspace(0,.5,65,device=device);db=torch.zeros(65,dtype=torch.long,device=device)
   de=torch_cluster.radius(dense,dense,r=1.,batch_x=db,batch_y=db,max_num_neighbors=32);counts=torch.bincount(de[0],minlength=65);assert torch.all(counts==32)
   semantics[device]={'dense65_radius_neighbor_counts':counts.cpu().tolist(),'dense65_radius_edges':de.cpu().tolist(),'fps':f.cpu().tolist(),'radius_edges':e.cpu().tolist(),'neighbor_limit':3}
  encode(prepared[:2]);torch.cuda.synchronize();warm_peak_allocated=torch.cuda.max_memory_allocated();warm_peak_reserved=torch.cuda.max_memory_reserved();torch.cuda.reset_peak_memory_stats();rows=[]
  for i,item in enumerate(ids):
   t=time.monotonic();one=encode(prepared[i:i+1])[0];repeat=encode(prepared[i:i+1])[0];torch.cuda.synchronize()
   drift={k:float(np.max(np.abs(one[k].astype(float)-repeat[k].astype(float)))) for k in one}
   assert max(drift.values())<=c['repeat_atol'],(item,drift)
   np.savez(out/(item+'.npz'),item_id=np.array(item),**one)
   rows.append({'item_id':item,'seconds':time.monotonic()-t,'repeat_maxabs':drift,'shapes':{k:list(v.shape) for k,v in one.items()},'range':{k:[float(v.min()),float(v.max())] for k,v in one.items()}})
   (out/'progress.json').write_text(json.dumps({'rows':i+1,'total':16,'pid':os.getpid()}));print(json.dumps({'rows':i+1,'seconds':rows[-1]['seconds']}),flush=True)
  pair=encode(prepared[:2]);isolation=[]
  for i in range(2):
   single=encode(prepared[i:i+1])[0];drift={k:float(np.max(np.abs(pair[i][k].astype(float)-single[k].astype(float)))) for k in single};assert max(drift.values())<=c['batch_atol'],drift;isolation.append(drift)
  peak=max(warm_peak_allocated,torch.cuda.max_memory_allocated())/2**30;peak_reserved=max(warm_peak_reserved,torch.cuda.max_memory_reserved())/2**30;assert peak<=c['cap_gib'];assert time.monotonic()-start<c['deadline_seconds']
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  import resource
  result={'status':'passed','labels_read':False,'pid':os.getpid(),'seconds':time.monotonic()-start,'rows':rows,'row_sha256':rowhash,'batch_isolation_maxabs':isolation,'native_semantics':semantics,'peak_allocated_gib':peak,'peak_reserved_gib':peak_reserved,'warm_peak_allocated_gib':warm_peak_allocated/2**30,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'strict_keys':96,'precision':'float32 TF32 disabled no autocast','input_sha256':c['input_sha256'],'config_sha256':sha(a.config),'artifacts':{p.name:sha(p) for p in out.glob('*.npz')}}
  (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 except BaseException as e:
  (out/'failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start},indent=2)+'\n');raise
if __name__=='__main__':main()
