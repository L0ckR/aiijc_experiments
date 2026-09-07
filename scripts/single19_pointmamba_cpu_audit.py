import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json,time,resource,hashlib,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.paths import build_file_index
from src.single19_ptv3_cpu import surface_samples
from src.single19_pointmamba_cpu import adapter

def sha(arrays):
 h=hashlib.sha256()
 for a in arrays:h.update(np.asarray(a).tobytes())
 return h.hexdigest()

def main():
 out=Path('reports/single19_pointmamba_cpu');out.mkdir(exist_ok=True);start=time.monotonic();records=[]
 rows=json.loads(Path('reports/single19_pointsam_cpu/audit.json').read_text())['records'];idx=build_file_index('data/AIC_data/train','.npz')
 assert len(rows)==8 and all(r['fold']==2 for r in rows)
 for row in rows:
  item=row['item_id']
  with np.load(idx[item],allow_pickle=False) as z:v,f=z['vertices'],z['faces']
  before=sha([v,f]);xyz,_,sampling=surface_samples(v,f,item,count=4096);variants={}
  for policy in ('metric','bbox_unit'):
   for remove in (False,True):
    data,stats=adapter(xyz,policy,remove);np.random.seed(919);np.random.random(10);again,repeat=adapter(xyz,policy,remove)
    assert all(np.array_equal(data[k],again[k]) for k in data) and stats==repeat
    assert np.isfinite(data['points']).all()
    variants[f'{policy}_remove{remove}']=dict(**stats,deterministic=True,sha256=sha(data.values()))
  assert sha([v,f])==before
  records.append(dict(item_id=item,fold=2,labels=row['labels'],raw_arrays_sha256=before,raw_arrays_unchanged=True,sampling=sampling,variants=variants))
 deps={n:importlib.util.find_spec(n) is not None for n in ('mamba_ssm','causal_conv1d','torch_scatter','torch_cluster','knn_cuda','torch_pointcloud','torch_geometric')}
 assert not torch.cuda.is_initialized()
 result=dict(records=records,processed=8,input_surface_points=4096,output_points=2048,groups=128,neighbors=32,sequence_tokens=256,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,dependencies=deps,no_gpu=True,no_checkpoint=True,no_colab=True,native_equivalence=False,summary={p:dict(mean_removed=float(np.mean([r['variants'][p+'_removeTrue']['removed'] for r in records])),max_removed=max(r['variants'][p+'_removeTrue']['removed'] for r in records),max_depth=max(r['variants'][p+'_removeTrue']['depth'] for r in records),hash_changed=sum(r['variants'][p+'_removeTrue']['sha256']!=r['variants'][p+'_removeFalse']['sha256'] for r in records)) for p in ('metric','bbox_unit')},source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path,['src/single19_pointmamba_cpu.py','scripts/single19_pointmamba_cpu_audit.py','tests/test_single19_pointmamba_cpu.py','reports/single19_pointmamba_candidate/metadata/converted_hilbert.py','reports/single19_pointmamba_candidate/metadata/converted_model.py'])})
 (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
if __name__=='__main__':main()
