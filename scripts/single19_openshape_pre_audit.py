"""CPU-only bounded real-input/support audit; no extraction cache or encoder forward."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,shutil,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from src.openshape_features import prepare_openshape_points
from src.paths import build_file_index,resolve_split_dir

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 support=Path('/tmp/openshape_demo_support');old=json.loads(Path('reports/single19_3d_encoder_weight_audit.json').read_text())
 hashes={p:sha(p) for p in old['support_source_sha256']};assert hashes==old['support_source_sha256']
 checkpoint=Path('data/pretrained/openshape_no_lvis/model.pt');assert sha(checkpoint)==old['weight_sha256']
 sys.path.insert(0,str(support));import openshape
 from openshape.pointnet_util import farthest_point_sample
 state=torch.load(checkpoint,map_location='cpu',weights_only=True);model=openshape.G14(state).eval()
 report={'strict_G14_load_pass':True,'weight_sha256':sha(checkpoint),'checkpoint_bytes':checkpoint.stat().st_size,'support_sha256':hashes,'support_git_revision':subprocess.check_output(['git','-C',str(support),'rev-parse','HEAD'],text=True).strip(),'support_dirty_files':subprocess.check_output(['git','-C',str(support),'diff','--name-only'],text=True).splitlines(),'model_parameters':sum(p.numel() for p in model.parameters()),'full_forward_run':False}
 del model,state
 manifest=json.loads(Path('reports/siglip_quality_rank_control/manifest.json').read_text());parts=[manifest['parts'][k]['ids'] for k in ('train','calibration','screen')];assert list(map(len,parts))==[1553,500,1021] and len(set(sum(parts,[])))==3074
 counts=json.loads(Path('reports/single19_topology_compact_face_counts.json').read_text());assert set(counts)==set(sum(parts,[]))
 report['compact_outliers']={'max_faces':max(counts.values()),'max_id':max(counts,key=counts.get),'over_1M_faces':sum(n>1_000_000 for n in counts.values()),'face_count_quantiles':np.quantile(list(counts.values()),[0,.5,.95,.99,1]).tolist()}
 index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz');selected=[i for i in parts[0] if counts[i]<50000][:8];rows=[];sample=None
 for item in selected:
  with np.load(index[item],allow_pickle=False) as mesh:
   v,f=mesh['vertices'],mesh['faces'];before=time.perf_counter();a=prepare_openshape_points(v,f,count=10000,seed=42);np.random.seed(123);np.random.random(17);b=prepare_openshape_points(v,f,count=10000,seed=42)
   assert a.shape==(6,10000) and np.isfinite(a).all() and np.array_equal(a,b) and np.all(a[3:]==np.float32(.4))
   rows.append({'id':item,'keys':mesh.files,'vertices_shape':list(v.shape),'vertices_dtype':str(v.dtype),'faces_shape':list(f.shape),'faces_dtype':str(f.dtype),'seconds_two_samples':time.perf_counter()-before,'sample_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'repeat_exact':True})
   if sample is None:sample=torch.from_numpy(a[:3].T.copy()).unsqueeze(0)
 torch.manual_seed(42);first=farthest_point_sample(sample,384);torch.manual_seed(43);second=farthest_point_sample(sample,384)
 with torch.random.fork_rng(devices=[]):torch.manual_seed(42);third=farthest_point_sample(sample,384)
 assert torch.equal(first,third) and not torch.equal(first,second)
 report['real_train_meshes']=rows;report['fps']={'input_points':10000,'groups':384,'seed42_repeat_equal':True,'seed42_vs43_different':True,'first_center_seed42':int(first[0,0]),'first_center_seed43':int(second[0,0]),'current_global_RNG_sensitive':True}
 report['disk']={'local_free_bytes':shutil.disk_usage('.').free,'points_cache_float32_bytes':3074*6*10000*4,'fps_indices_int32_bytes':3074*384*4,'group_indices_int32_bytes':3074*384*64*4,'two_seed_two_arm_full_model_checkpoints_float32_lower_bytes':4*32326851*4}
 report['max_mesh_float64_tri_array_bytes']=max(counts.values())*3*3*8
 Path('reports/single19_openshape_pre_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
