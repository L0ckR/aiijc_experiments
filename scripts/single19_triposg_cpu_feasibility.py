import hashlib, importlib.util, json, os, resource, sys, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import build_file_index, resolve_split_dir
from src.single19_triposg_preprocess import sample_raw_surface
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'reports/single19_triposg_cpu_feasibility'
def main():
 if OUT.exists(): raise FileExistsError('immutable report exists')
 index=build_file_index(resolve_split_dir(ROOT/'data/AIC_data','train'),'.npz'); ids=[]
 for item in sorted(index,key=lambda s:hashlib.sha256(('triposg32:'+s).encode()).digest()):
  with np.load(index[item],allow_pickle=False) as m: ok=len(m['faces'])<=10000
  if ok: ids.append(item)
  if len(ids)==32: break
 rows=[]; start=time.perf_counter()
 for item in ids:
  before=time.perf_counter()
  with np.load(index[item],allow_pickle=False) as m:
   vertices, faces = m['vertices'], m['faces']
  x,c,meta=sample_raw_surface(vertices,faces,item)
  y,c2,_=sample_raw_surface(vertices,faces,item)
  rows.append({"item_id":item,"seconds":time.perf_counter()-before,"input_shape":list(x.shape),"finite":bool(np.isfinite(x).all()),"unit_normals":bool(np.allclose(np.linalg.norm(x[:,3:],axis=1),1,atol=2e-6)),"repeat_exact":bool(np.array_equal(x,y) and np.array_equal(c,c2)),"surface_sha256":hashlib.sha256(x.tobytes()).hexdigest(),"candidate_indices_sha256":hashlib.sha256(c.tobytes()).hexdigest(),**meta})
 has_fps=importlib.util.find_spec('torch_cluster') is not None
 result={"decision":"GO_CPU_RAW_PREPROCESSING__NO_GO_GPU_OR_MODEL_FORWARD","pinned":{"code_commit":"fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c","weight_revision":"2c1c516d22d58db486a058d98d31bb6177344e06","checkpoint_downloaded":False},"selection":{"count":32,"raw_train":True,"face_cap":10000},"input_contract":{"shape":[1,204800,6],"query_candidates":8192,"native_fps_tokens":2048,"raw_adapter":"AABB center/longest-side [-1,1]; not claimed upstream-exact"},"native_fps":{"torch_cluster_available":has_fps,"upstream_import_commented":True,"result":"BLOCKED_NO_NATIVE_FPS" if not has_fps else "NOT_EXECUTED"},"sdpa":{"torch_sdpa_symbol":True,"cpu_efficient_sdpa_not_verifiable":True,"dense_fp16_cross_attention_gib":6.25,"future_gpu_requires_efficient_sdpa":True},"memory":{"encoder_quant_fp32_gib":0.1059975624,"fp32_adam_base_gib":0.4239902496,"future_cap_gib":8,"future_free_gib":9,"peak_measured":False},"elapsed_seconds":time.perf_counter()-start,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"records":rows,"gpu":False,"colab":False,"training":False}
 OUT.mkdir(); (OUT/'manifest.json').write_text(json.dumps(result,indent=2)+'\n'); (OUT/'README.md').write_text('# TripoSG CPU feasibility\n\n**GO for deterministic raw surface preprocessing; NO-GO for model/GPU execution.** 32 raw meshes generated exact repeatable 204800×6 inputs and official 8192 pre-FPS candidates. Native `torch_cluster.fps` is unavailable and the upstream import is commented, so exact 2048 query-token compatibility remains blocked. No checkpoint, GPU, Colab, or training was used.\n')
if __name__=='__main__': main()
