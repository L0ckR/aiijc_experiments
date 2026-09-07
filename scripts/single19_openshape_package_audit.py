"""Independent CPU package/raw-input audit, bounded120seconds, no forward or GPU."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from src.paths import build_file_index,resolve_split_dir

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 start=time.monotonic();package=Path('reports/single19_openshape_package');manifest=json.loads((package/'manifest.json').read_text())['sha256'];initial=sha(package/'manifest.json')
 actual={str(p.relative_to(package)) for p in package.rglob('*') if p.is_file()}
 assert actual==set(manifest)|{'manifest.json'}
 for name,digest in manifest.items():
  p=package/name
  assert not p.is_symlink() and p.resolve().is_relative_to(package.resolve()) and sha(p)==digest
 config=json.loads((package/'config.json').read_text());data=np.load(package/'data.npz',allow_pickle=False);old=json.loads(Path('reports/siglip_quality_rank_control/manifest.json').read_text());parts=[old['parts'][k]['ids'] for k in ('train','calibration','screen')];ids=sum(parts,[])
 assert list(map(len,parts))==[1553,500,1021] and len(set(ids))==3074 and data['ids'].tolist()==ids
 assert config['parts']==dict(zip(('train','calibration','screen'),parts)) and set(config['npz_sha256'])==set(ids)
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv').set_index('item_id').loc[ids,'fold'].to_numpy()
 from src.config import TARGET_COLUMNS
 assert np.array_equal(data['y'],labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)) and np.array_equal(data['folds'],folds) and (folds[:1553]==2).all() and (folds[1553:]==1).all()
 raw=data['raw_geometry'];mean=raw[:1553].mean(0);std=raw[:1553].std(0).clip(1e-6)
 assert raw.shape==(3074,6) and np.isfinite(raw).all() and np.array_equal(data['geometry_mean'],mean) and np.array_equal(data['geometry_std'],std) and np.array_equal(data['g'],np.clip((raw-mean)/std,-10,10))
 index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz');total=0
 for n,item in enumerate(ids):
  if time.monotonic()-start>120:raise TimeoutError('Bounded raw hash audit120seconds')
  assert sha(index[item])==config['npz_sha256'][item];total+=index[item].stat().st_size
  if (n+1)%500==0:print('RAW_HASH_VERIFIED',n+1,flush=True)
 weight=Path('data/pretrained/openshape_no_lvis/model.pt');assert sha(weight)==config['weight_sha256']=='b2063df60de050a039bba694920157ae6ce942991fe463ce76f5b89d95a2e0cb'
 support_old=json.loads(Path('reports/single19_3d_encoder_weight_audit.json').read_text())
 for name,digest in support_old['support_source_sha256'].items():assert sha(package/'support/openshape'/Path(name).name)==digest
 from src.single19_openshape_gate import raw_geometry,sample_item
 for item in parts[0][:3]:
  i=ids.index(item)
  with np.load(index[item],allow_pickle=False) as mesh:assert np.array_equal(raw_geometry(mesh['vertices']),raw[i])
 assert sha(package/'manifest.json')==initial
 largest=json.loads(Path('reports/single19_openshape_largest_compact_cpu.json').read_text());assert largest['finite'] and largest['point_shape']==[6,10000] and largest['gpu'] is False and largest['peak_rss_mib']<2048
 result={'status':'pass','package_manifest_sha256':initial,'package_files_verified':len(manifest),'rows':3074,'part_lengths':[1553,500,1021],'all3074_raw_npz_sha_verified':True,'raw_npz_bytes_hashed':total,'reference_labels_folds_exact':True,'train_only_geometry_scaler_exact':True,'real_raw_geometry_rechecked':3,'point_cache_exists':False,'point_cache_contract':'on-demand deterministic area sampling; only raw geometry/labels/IDs are packaged, fresh1280 warm descriptors made during future run','weight_sha256':sha(weight),'support_sha256_matches_prior_dirty_review':True,'largest_cpu_evidence':largest,'gpu_used':False,'producer_artifacts_changed':False,'elapsed_seconds':time.monotonic()-start,'limitations':['No fullGPU smoke or all3074-point extraction performed','Launcher review path currently single19_openshape_independent_review.json, whereas this second review requested package_independent_review.json; parent must reconcile explicitly']}
 Path('reports/single19_openshape_package_independent_review.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
