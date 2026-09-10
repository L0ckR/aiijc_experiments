"""Fresh-only CPU point extension using immutable historical sampler; no targets."""
import argparse,hashlib,json,os,sys,time,traceback,resource,shutil,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['CUDA_VISIBLE_DEVICES']=''
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);report=Path(c['report'])
 if out.exists() and any(out.iterdir()):raise RuntimeError('Refuse nonempty output; no implicit resume')
 out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
 try:
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  import numpy as np,pandas as pd,torch
  from src.single19_openshape_gate import sample_item
  torch.set_num_threads(2);assert np.__version__==c['numpy_version'];assert sys.version.split()[0]==c['python_version']
  assert not torch.cuda.is_initialized()
  allids=pd.read_csv(c['canonical_train'],usecols=['item_id'],dtype=str)['item_id'].tolist();assert len(allids)==len(set(allids))==8964
  old=json.loads(Path(c['old_complete']).read_text());known=old['ids'];assert len(known)==len(set(known))==3074
  remaining=[x for x in allids if x not in set(known)];assert len(remaining)==5890
  original=json.loads(Path(c['manifest']).read_text());first16=original['parts']['train']['ids'][:16];assert first16==known[:16]
  records=json.loads(Path(c['mesh_manifest']).read_text());assert set(records)==set(first16+remaining)
  if c['stage']=='full':
   parent=json.loads(Path(c['resource_results']).read_text());assert parent['status']=='completed' and parent['known16_exact'] is True;assert parent['source_sha256']==sha(__file__);assert parent['numpy_version']==np.__version__;assert parent['config_sha256']==c['resource_config_sha256']
  else:assert c['stage']=='resource'
  targets=remaining if c['stage']=='full' else remaining[:16];assert targets==c['target_ids']
  need=len(targets)*6*10000*4+256*1024**2;assert shutil.disk_usage(out).free>need
  oldarr=np.load(Path(c['old_complete']).parent/'points.npy',mmap_mode='r');replay=[]
  def sample(item):
   rec=records[item];path=Path(rec['path']);assert sha(path)==rec['sha256'],item
   with np.load(path,allow_pickle=False) as mesh:points=sample_item(mesh['vertices'],mesh['faces'],item,10000)
   assert sha(path)==rec['sha256'],item
   assert points.shape==(6,10000) and points.dtype==np.float32 and np.isfinite(points).all()
   assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024<=c['rss_cap_mib']
   assert time.monotonic()-started<c['deadline_seconds']
   return points
  for item in first16:
   p=sample(item);h=hashlib.sha256(p.tobytes(order='C')).hexdigest();assert h==old['point_row_sha256'][item];assert np.array_equal(p,oldarr[known.index(item)]);replay.append({'item_id':item,'sha256':h})
  write(report/'known16_replay.json',{'exact':True,'rows':replay});print('Known16 sampler bytes exact PASS',flush=True)
  mm=np.lib.format.open_memmap(out/'points.npy',mode='w+',dtype=np.float32,shape=(len(targets),6,10000));hashes={};timings=[]
  for i,item in enumerate(targets):
   t=time.monotonic();p=sample(item);mm[i]=p;hashes[item]=hashlib.sha256(p.tobytes(order='C')).hexdigest();timings.append({'item_id':item,'seconds':time.monotonic()-t})
   if (i+1)%32==0 or i+1==len(targets):
    mm.flush();progress={'pid':os.getpid(),'rows':i+1,'total':len(targets),'seconds':time.monotonic()-started};write(report/'progress.json',progress);print(json.dumps(progress),flush=True)
  mm.flush();del mm
  for p,h in c['input_sha256'].items():assert sha(p)==h,p
  assert not torch.cuda.is_initialized()
  result={'status':'completed','complete':True,'stage':c['stage'],'rows':len(targets),'ids':targets,'point_row_sha256':hashes,'npz_sha256':{x:records[x]['sha256'] for x in targets},'sampler_sha256':sha('src/single19_openshape_gate.py'),'source_sha256':sha(__file__),'config_sha256':sha(a.config),'numpy_version':np.__version__,'python_version':sys.version.split()[0],'known16_exact':True,'shape':[len(targets),6,10000],'dtype':'float32','point_count':10000,'points_sha256':sha(out/'points.npy'),'points_bytes':(out/'points.npy').stat().st_size,'seconds':time.monotonic()-started,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'gpu_initialized':False,'label_columns_read':False,'timings':timings,'input_sha256':c['input_sha256']}
  write(report/'results.json',result);write(out/'complete.json',result)
 except BaseException as e:
  write(report/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-started});raise
if __name__=='__main__':main()
