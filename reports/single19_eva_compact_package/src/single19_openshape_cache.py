"""Content-addressed deterministic point cache; no labels or GPU operations."""
import hashlib,json,os,resource,shutil,time
from pathlib import Path
import numpy as np
from src.single19_openshape_gate import sample_item

def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def content_key(ids,npz_sha,sampler_sha,count=10000):
 if len(ids)!=len(set(ids)) or set(ids)!=set(npz_sha):raise ValueError('Cache IDs/hash coverage mismatch')
 specification={'version':1,'ids':list(ids),'npz_sha256':npz_sha,'sampler_sha256':sampler_sha,'point_count':count,'dtype':'float32'}
 return hashlib.sha256(json.dumps(specification,sort_keys=True,separators=(',',':')).encode()).hexdigest(),specification

def build_cache(base,ids,paths,npz_sha,sampler_sha,count=10000,deadline=3600):
 key,spec=content_key(ids,npz_sha,sampler_sha,count);base=Path(base);base.mkdir(parents=True,exist_ok=True);out=base/key
 if out.exists():raise FileExistsError('Never overwrite partial or complete cache; verify/review explicitly')
 required=len(ids)*6*count*4+256*1024**2
 if shutil.disk_usage(base).free<required:raise RuntimeError('Insufficient cache disk')
 out.mkdir();(out/'claim').write_text(str(os.getpid()));start=time.monotonic();array=np.lib.format.open_memmap(out/'points.npy',mode='w+',dtype=np.float32,shape=(len(ids),6,count));rows={}
 for i,item in enumerate(ids):
  if time.monotonic()-start>deadline:raise TimeoutError('CPU cache deadline, no complete manifest')
  if digest(paths[item])!=npz_sha[item]:raise ValueError('NPZ bytes mismatch '+item)
  with np.load(paths[item],allow_pickle=False) as mesh:points=sample_item(mesh['vertices'],mesh['faces'],item,count)
  if points.shape!=(6,count) or not np.isfinite(points).all():raise ValueError('Invalid sampled points '+item)
  array[i]=points;rows[item]=hashlib.sha256(points.tobytes(order='C')).hexdigest()
  if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>3*1024**2:raise MemoryError('CPU cache RSS exceeded3GiB; no completion')
  if (i+1)%100==0:array.flush();print('POINT_CACHE',i+1,len(ids),'seconds',round(time.monotonic()-start,1),flush=True)
 array.flush();del array
 result={'complete':True,'content_key':key,**spec,'shape':[len(ids),6,count],'point_row_sha256':rows,'points_sha256':digest(out/'points.npy'),'points_bytes':(out/'points.npy').stat().st_size,'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'cpu_only':True}
 temp=out/'complete.json.tmp'
 with temp.open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
 (out/'points.npy').chmod(0o444);temp.replace(out/'complete.json');(out/'complete.json').chmod(0o444)
 return out,result

def verify_cache(path,ids,npz_sha,sampler_sha,count=10000):
 path=Path(path);key,_=content_key(ids,npz_sha,sampler_sha,count);record=json.loads((path/'complete.json').read_text())
 if path.name!=key or record.get('content_key')!=key or record.get('complete') is not True or record.get('ids')!=list(ids) or record.get('sampler_sha256')!=sampler_sha:raise ValueError('Wrong content-addressed cache identity')
 if record.get('npz_sha256')!=npz_sha or record.get('shape')!=[len(ids),6,count] or record.get('point_count')!=count:raise ValueError('Cache specification mismatch')
 p=path/'points.npy'
 if p.stat().st_size!=record['points_bytes'] or digest(p)!=record['points_sha256']:raise ValueError('Cache file hash mismatch')
 array=np.load(p,mmap_mode='r',allow_pickle=False)
 if array.dtype!=np.float32 or list(array.shape)!=record['shape']:raise ValueError('Cache array format mismatch')
 if set(record['point_row_sha256'])!=set(ids):raise ValueError('Missing row hashes')
 for i,item in enumerate(ids):
  if not np.isfinite(array[i]).all() or hashlib.sha256(array[i].tobytes(order='C')).hexdigest()!=record['point_row_sha256'][item]:raise ValueError('Point row hash mismatch')
 return array,record
