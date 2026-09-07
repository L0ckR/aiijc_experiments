"""Strict pretrained CPU reference smoke; explicitly NOT native-op launch readiness."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1'
import sys,json,time,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np,torch,torch_pointcloud as tp
from safetensors.torch import load_file
import torch_pointcloud.layers.pointnext_blocks as blocks
from scripts.single19_pointnext_cpu_probe import cpu_fps,cpu_radius

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);start=time.monotonic();candidate=json.loads(Path('reports/single19_pointnext_candidate.json').read_text());weight=Path('data/pretrained/pointnext_sm_c64/model.safetensors');assert weight.stat().st_size==candidate['weight_bytes'] and sha(weight)==candidate['weight_sha256']
 for name,h in candidate['local_source_sha256'].items():assert sha(name)==h
 torch.manual_seed(42);model=tp.create_model('pointnext-sm-c64.modelnet40.openpoints',task='classification',pretrained=False);state=load_file(str(weight));model.load_state_dict(state,strict=True);assert set(state)==set(model.state_dict());model.eval()
 protocol=json.loads(Path('reports/single19_openshape_launch_protocol.json').read_text());cache=Path(protocol['point_cache']);assert sha(cache/'complete.json')==protocol['point_cache_manifest_sha256'];record=json.loads((cache/'complete.json').read_text());ids=record['ids'][:2];expected=json.loads(Path('reports/siglip_quality_rank_control/manifest.json').read_text())['parts']['train']['ids'][:2];assert ids==expected
 allpoints=np.load(cache/'points.npy',mmap_mode='r');xyz=[]
 for i,item in enumerate(ids):
  assert hashlib.sha256(allpoints[i].tobytes()).hexdigest()==record['point_row_sha256'][item];xyz.append(torch.tensor(np.array(allpoints[i,:3].T,copy=True)))
 pos=torch.cat(xyz);batch=torch.arange(2).repeat_interleave(10000);idx=cpu_fps(pos,batch,ratio=.1024,random_start=False);assert len(idx)==2048
 x=pos[idx].detach().requires_grad_();batch=batch[idx]
 # Explicit reference substitution only in this private process; installed source stays unchanged.
 blocks.fps=cpu_fps;blocks.radius=cpu_radius
 class CPUGroupMax(torch.nn.Module):
  def forward(self,x,batch):return torch.stack([x[batch==b].max(0).values for b in batch.unique(sorted=True)])
 model.global_pool=CPUGroupMax();nodes,positions,b=model.forward_features(x,x,batch);features=model.forward_head(nodes,positions,b,pre_logits=True);assert features.shape==(2,1024) and torch.isfinite(features).all();features.square().mean().backward()
 gradients={n:float(p.grad.abs().sum()) for n,p in model.named_parameters() if p.grad is not None};assert gradients and all(np.isfinite(v) for v in gradients.values());first=next(model.parameters());assert first.grad is not None and first.grad.abs().sum()>0 and torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
 for k,v in model.state_dict().items():assert torch.equal(v,state[k]),k
 for name,h in candidate['local_source_sha256'].items():assert sha(name)==h
 report={'status':'blocked_native_ops_not_launch_ready','weight_sha256':sha(weight),'weight_bytes':weight.stat().st_size,'strict_state_keys':len(state),'state_mapping':'identity, strict=True, no dropped or renamed tensors','source_sha256':candidate['local_source_sha256'],'torch':torch.__version__,'torch_cuda':torch.version.cuda,'native_cluster_present':importlib.util.find_spec('torch_cluster') is not None,'native_scatter_present':importlib.util.find_spec('torch_scatter') is not None,'reference_grouping_only':True,'native_equivalence_verified':False,'real_train_ids':ids,'point_cache_manifest_sha256':protocol['point_cache_manifest_sha256'],'input_shape':[2,1024,3],'feature_shape':list(features.shape),'finite_nonzero_input_gradient':True,'finite_nonzero_stem_gradient':True,'parameter_gradients_present':len(gradients),'first_gradient_l1':float(first.grad.abs().sum()),'weights_and_buffers_unchanged':True,'seconds':time.monotonic()-start,'gpu':False,'optimizer_steps':0,'package_ready':False,'blocker':'No torch_cluster/torch_scatter wheels at official torch2.14 CPU/cu130 indices. Installed CUDA12.0/12.9 major mismatch with torchCUDA13.0 rejected by cpp_extension. No guard bypass/environment mutation.'};Path('reports/single19_pointnext_pretrained_cpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
