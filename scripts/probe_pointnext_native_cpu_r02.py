"""No CUDA initialization: native imports, CPU ops and strict checkpoint architecture."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1'
import json,hashlib,time,sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
r=Path('experiments/dino/reports/20260910_pointnext_native_runtime_r01')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
t=time.monotonic()
try:
 import torch,torch_cluster,torch_scatter
 torch.set_num_threads(2)
 import torch_pointcloud as tp
 from safetensors.torch import load_file
 assert torch.__version__=='2.1.0+cu118'
 candidate=json.loads(Path('reports/single19_pointnext_candidate.json').read_text())
 sourcepins={}
 site=Path(tp.__file__).parent
 for p,h in candidate['local_source_sha256'].items():
  rel=p.split('/torch_pointcloud/',1)[1];actual=site/rel;assert sha(actual)==h,actual;sourcepins[str(actual)]=h
 weight=Path('data/pretrained/pointnext_sm_c64/model.safetensors');assert sha(weight)==candidate['weight_sha256']
 model=tp.create_model('pointnext-sm-c64.modelnet40.openpoints',task='classification',pretrained=False).eval();state=load_file(str(weight));model.load_state_dict(state,strict=True);assert len(state)==96
 points=torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
 batch=torch.zeros(4,dtype=torch.long)
 fps=torch_cluster.fps(points,batch,ratio=.5,random_start=False);edges=torch_cluster.radius(points,points,r=1.01,batch_x=batch,batch_y=batch,max_num_neighbors=4)
 pooled=torch_scatter.scatter_max(torch.arange(4,dtype=torch.float32),batch,dim=0)[0]
 assert fps.numel()==2 and edges.shape[0]==2 and pooled.item()==3
 assert not torch.cuda.is_initialized()
 result={'status':'passed','gpu_initialized':False,'torch':torch.__version__,'torch_cluster':torch_cluster.__version__,'torch_scatter':torch_scatter.__version__,'converter':tp.__version__,'weight_sha256':sha(weight),'strict_keys':len(state),'parameters':sum(p.numel() for p in model.parameters()),'fps_indices':fps.tolist(),'radius_edges':edges.tolist(),'source_sha256':sourcepins,'native_paths':{'cluster':torch_cluster.__file__,'scatter':torch_scatter.__file__,'torch':torch.__file__},'seconds':time.monotonic()-t,'limitation':'Converter declares Torch>=2.5; successful2.1 imports/architecture/nativeCPUops do not yet establish fullforward/GPUcompatibility.'}
 (r/'cpu_import_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
except BaseException as e:
 (r/'cpu_import_failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-t},indent=2)+'\n');raise
