import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json,time,resource,hashlib,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.paths import build_file_index
from src.single19_ptv3_cpu import surface_samples
from src.single19_fcgf_cpu import occupancy


def sha(*arrays):
 h=hashlib.sha256()
 for a in arrays:h.update(np.asarray(a).tobytes())
 return h.hexdigest()


def main():
 start=time.monotonic();out=Path('reports/single19_fcgf_cpu');out.mkdir(exist_ok=True)
 candidate=Path('reports/single19_fcgf_candidate');decision=json.loads((candidate/'decision.json').read_text())
 for p,d in decision['metadata_sha256'].items():assert hashlib.sha256((candidate/p).read_bytes()).hexdigest()==d
 source=(candidate/'metadata/source_util__misc.py').read_text()
 assert 'np.floor(xyz / voxel_size)' in source and 'np.ones((len(xyz), 1))' in source and 'sparse_quantize' in source
 rows=json.loads(Path('reports/single19_pointsam_cpu/audit.json').read_text())['records'];assert len(rows)==8 and all(r['fold']==2 for r in rows)
 idx=build_file_index('data/AIC_data/train','.npz');records=[]
 for row in rows:
  item=row['item_id']
  with np.load(idx[item],allow_pickle=False) as z:v,f=z['vertices'],z['faces']
  before=sha(v,f);xyz,normals,sampling=surface_samples(v,f,item,count=10000)
  xyz2,n2,_=surface_samples(v,f,item,count=10000);assert np.array_equal(xyz,xyz2)
  variants={}
  for policy in ('metric','bbox_unit'):
   a,s=occupancy(xyz,policy);np.random.seed(217);np.random.random(12);b,t=occupancy(xyz,policy)
   assert s==t and all(np.array_equal(a[k],b[k]) for k in a)
   rep=normals[a['indices']][a['inverse']].astype(float)
   angle=np.rad2deg(np.arccos(np.clip((normals.astype(float)*rep).sum(1),-1,1)))
   # Grid phase test: half-cell translation after each policy's chosen normalization.
   normalized=(xyz-np.array(s['center']))/s['coordinate_scale']
   shifted,ss=occupancy(normalized+.0125,'metric')
   variants[policy]=dict(**s,deterministic=True,hash=sha(*a.values()),
    fraction_representative_normal_difference_over15deg=float((angle>15).mean()),
    half_cell_shift_voxels=ss['occupied_voxels'],half_cell_shift_count_delta=ss['occupied_voxels']-s['occupied_voxels'],
    active_budget_10k=s['occupied_voxels']<=10000)
  assert sha(v,f)==before
  records.append(dict(item_id=item,fold=2,labels=row['labels'],source_file_sha256=hashlib.sha256(idx[item].read_bytes()).hexdigest(),raw_arrays_sha256=before,raw_arrays_unchanged=True,sampling=sampling,variants=variants))
 deps={n:importlib.util.find_spec(n) is not None for n in ['MinkowskiEngine','warpconvnet','torch_scatter','open3d']}
 # Execute source import only in a subprocess with all GPU devices hidden; missing first dependency must fail before model construction.
 import subprocess
 probe=subprocess.run([sys.executable,'-c',"import runpy; runpy.run_path('reports/single19_fcgf_candidate/metadata/source_model__resunet.py')"],capture_output=True,text=True,timeout=20,env=dict(os.environ))
 raw_probe=probe
 assert probe.returncode!=0
 probe=subprocess.run([sys.executable,'-c',"from pathlib import Path; s=Path('reports/single19_fcgf_candidate/metadata/source_model__resunet.py').read_text(); exec(compile('\\n'.join(s.splitlines()[1:]),'pinned_resunet_without_encoding_cookie','exec'))"],capture_output=True,text=True,timeout=20,env=dict(os.environ))
 assert probe.returncode!=0 and 'MinkowskiEngine' in probe.stderr
 result=dict(processed=8,points_per_mesh=10000,records=records,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
  dependencies=deps,source_import_probe=dict(raw_returncode=raw_probe.returncode,raw_stderr=raw_probe.stderr,encoding_cookie_removed_returncode=probe.returncode,encoding_cookie_removed_stderr=probe.stderr,model_constructed=False),
  no_checkpoint=True,no_gpu=True,no_colab=True,no_packages_built=True,native_sparse_quantize_executed=False,
  summary={p:dict(min_voxels=min(r['variants'][p]['occupied_voxels'] for r in records),max_voxels=max(r['variants'][p]['occupied_voxels'] for r in records),mean_retention=float(np.mean([r['variants'][p]['retained_fraction'] for r in records])),mean_normal_disagreement_over15deg=float(np.mean([r['variants'][p]['fraction_representative_normal_difference_over15deg'] for r in records])),max_abs_half_cell_voxel_delta=max(abs(r['variants'][p]['half_cell_shift_count_delta']) for r in records),near_origin_points=sum(r['variants'][p]['near_origin_points'] for r in records)) for p in ('metric','bbox_unit')},
  source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in map(Path,['src/single19_fcgf_cpu.py','scripts/single19_fcgf_cpu_audit.py','tests/test_single19_fcgf_cpu.py','reports/single19_fcgf_candidate/metadata/source_util__misc.py'])})
 (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('records','source_hashes')},indent=2))
if __name__=='__main__':main()
