"""CPU-only official grouping/source comparison on three prepared train objects."""
import sys,types,importlib.util,json,time,hashlib,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from src.single19_uni3d_grouping import group_cpu,fps_indices

def main():
 torch.set_num_threads(2);path=ROOT/'reports/single19_uni3d_metadata/models_point_encoder.py'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='3967a6b84b44314a81c75093bd36a3950eebb3eb96a782b2c6078234eebc6c39'
 extension=types.ModuleType('pointnet2_ops')
 extension.pointnet2_utils=types.SimpleNamespace(furthest_point_sample=lambda x,n:torch.from_numpy(np.stack([fps_indices(row.numpy(),n) for row in x])),gather_operation=lambda x,idx:torch.gather(x,2,idx.unsqueeze(1).expand(-1,3,-1)))
 sys.modules['pointnet2_ops']=extension
 spec=importlib.util.spec_from_file_location('official_grouping',path);official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
 cache=json.loads((ROOT/'reports/single19_openshape_point_cache.json').read_text());data=np.load(Path(cache['path'])/'points.npy',mmap_mode='r');ids=json.loads((Path(cache['path'])/'complete.json').read_text())['ids'];rows=[]
 for i in range(3):
  x=torch.from_numpy(np.array(data[i].T,copy=True)).unsqueeze(0);start=time.monotonic();a=group_cpu(x);b=official.Group(512,64)(x[:,:,:3].contiguous(),x[:,:,3:].contiguous())
  assert all(torch.equal(left,right) for left,right in zip(a[:3],b))
  rows.append({'item_id':ids[i],'points':10000,'groups':512,'neighbors':64,'official_cpu_group_features_equal':True,'seconds':time.monotonic()-start,'center_indices_sha256':hashlib.sha256(a[3].numpy().tobytes()).hexdigest(),'neighbor_indices_sha256':hashlib.sha256(a[4].numpy().tobytes()).hexdigest()})
 result={'rows':rows,'source_semantics_fps_tests':True,'CUDA_extension_equivalence':False,'limitation':'Official Group executed on CPU with source-ported FPS extension stub; this is not a real CUDA comparison. CPU/CUDA FMA and topk ties remain unverified.','peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'GPU':False}
 (ROOT/'reports/single19_uni3d_grouping_real.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
