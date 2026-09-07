"""Bounded raw AIC PTv3 input/attention audit. No network/model/checkpoint/GPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import importlib.util,importlib.metadata
import hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.single19_ptv3_cpu import surface_samples,voxel_adapter,patch_attention
from src.paths import build_file_index

META=Path('reports/single19_ptv3_candidate/metadata')
SOURCE=META/'pointcept__pointcept__datasets__transform.py'

def sha(*arrays):
 h=hashlib.sha256()
 for a in arrays:h.update(np.asarray(a).tobytes())
 return h.hexdigest()

def main():
 out=Path('reports/single19_ptv3_cpu');out.mkdir(exist_ok=True)
 candidate=json.loads(Path('reports/single19_ptv3_candidate/decision.json').read_text())
 for name,digest in candidate['metadata_sha256'].items():
  assert hashlib.sha256((Path('reports/single19_ptv3_candidate')/name).read_bytes()).hexdigest()==digest,name
 config=(META/'hf__scannet200-semseg-pt-v3m1-0-base__config.py').read_text()
 assert "feat_keys=('color', 'normal')" in config and 'grid_size=0.02' in config and 'enable_flash=True' in config
 assert 'shuffle_orders=True' in config and 'np.random.randint' in SOURCE.read_text()
 dependencies={'torch':torch.__version__,'cuda_hidden':True,'cuda_initialized_before':torch.cuda.is_initialized()}
 for name in ('spconv','torch_scatter','flash_attn','addict'):
  dependencies[name]={'available':importlib.util.find_spec(name) is not None}
  try:dependencies[name]['version']=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:dependencies[name]['version']=None
 rows=json.loads(Path('reports/single19_pointsam_cpu/audit.json').read_text())['records'];assert len(rows)==8 and all(r['fold']==2 for r in rows)
 idx=build_file_index('data/AIC_data/train','.npz');records=[];start_all=time.monotonic()
 for row in rows:
  item=row['item_id']
  with np.load(idx[item],allow_pickle=False) as z:v,f=z['vertices'],z['faces']
  raw_hash=sha(v,f);start=time.monotonic();xyz,normals,sampling=surface_samples(v,f,item)
  xyz2,n2,_=surface_samples(v,f,item)
  assert np.array_equal(xyz,xyz2) and np.array_equal(normals,n2)
  record=dict(item_id=item,fold=2,labels=row['labels'],source_sha256=hashlib.sha256(idx[item].read_bytes()).hexdigest(),sampling=sampling,
    sample_deterministic=True,raw_arrays_unchanged=True,raw_arrays_sha256=raw_hash,source_point_sha256=sha(xyz,normals),variants={})
  for policy in ('metric','bbox_unit'):
   data,stats=voxel_adapter(xyz,normals,item,SOURCE,policy)
   np.random.seed(19);np.random.random(61)
   repeat,again=voxel_adapter(xyz,normals,item,SOURCE,policy)
   assert all(np.array_equal(data[k],repeat[k]) for k in data) and stats==again
   assert np.isfinite(data['coord']).all() and np.isfinite(data['feat']).all()
   np.testing.assert_allclose(np.linalg.norm(data['feat'][:,3:],axis=1),1,atol=1e-6)
   np.testing.assert_array_equal(data['feat'][:,:3],0)
   # Difference between each input normal and the single representative retained in its voxel.
   rep=normals[data['sample_index']][data['inverse']]
   angles=np.rad2deg(np.arccos(np.clip((normals.astype(float)*rep).sum(1),-1,1)))
   record['variants'][policy]=dict(stats=stats,shape_feat=list(data['feat'].shape),hash=sha(*[data[k] for k in sorted(data)]),deterministic=True,
       representative_normal_fraction_over15deg=float(np.mean(angles>15)),finite_unit_normals=True,
       active_voxel_budget_10k=len(data['feat'])<=10000)
  assert raw_hash==sha(v,f)
  record['seconds']=time.monotonic()-start;records.append(record)
 q=torch.zeros(2,1024,4);value=q.clone();value[:,:512]=1
 full=patch_attention(q,q,value,1024);small=patch_attention(q,q,value,128)
 gen=torch.Generator().manual_seed(42);q=torch.randn(2,128,16,generator=gen);k=torch.randn(2,128,16,generator=gen);v=torch.randn(2,128,16,generator=gen)
 manual=patch_attention(q,k,v,128);sdpa=torch.nn.functional.scaled_dot_product_attention(q,k,v)
 attention=dict(scope='CPU FP32 attention formula on preordered no-padding fixtures, not actual FlashAttention or full PTv3',patch1024_vs128_max_abs=float((full-small).abs().max()),patch1024_vs128_mean_abs=float((full-small).abs().mean()),same_patch_manual_vs_cpu_sdpa_max_abs=float((manual-sdpa).abs().max()),native_flash_executed=False,full_model_executed=False,source_uses_direct_flash_not_sdpa=True)
 dependencies['cuda_initialized_after']=torch.cuda.is_initialized();assert not dependencies['cuda_initialized_before'] and not dependencies['cuda_initialized_after']
 result=dict(processed=8,points_per_mesh=10000,face_budget=100000,seconds=time.monotonic()-start_all,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
   records=records,attention=attention,dependencies=dependencies,no_checkpoint=True,no_gpu=True,no_colab=True,
   normalization_precision='surface XYZ float32 from bounded sampler, raw-coordinate reconstruction/voxel transforms float64, model coord float32',
   deterministic_policy='pinned GridSample train representative rule with per-item local RandomState; global RNG untouched. Future model must also freeze/seed shuffled serialization orders.',
   summary={policy:dict(voxels_min=min(r['variants'][policy]['stats']['surviving_voxels'] for r in records),voxels_max=max(r['variants'][policy]['stats']['surviving_voxels'] for r in records),mean_retention=float(np.mean([r['variants'][policy]['stats']['retention'] for r in records])),serialization_depth_failures=sum(not r['variants'][policy]['stats']['serialization_depth_supported'] for r in records)) for policy in ('metric','bbox_unit')},
   source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('src/single19_ptv3_cpu.py'),Path('src/single19_dora_raw_policy.py'),Path('scripts/single19_ptv3_cpu_audit.py'),Path('tests/test_single19_ptv3_cpu.py'),SOURCE,META/'model.py']})
 (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
if __name__=='__main__':main()
