import sys,types,importlib.util,json,time,hashlib
from pathlib import Path
import torch,timm
from types import SimpleNamespace
root=Path('/home/lockr/projects/ai_challenge_main_stage');p=root/'reports/single19_uni3d_metadata/models_point_encoder.py'
# Source inspected; mocked extension import is never invoked by meta grouping.
module=types.ModuleType('pointnet2_ops');module.pointnet2_utils=SimpleNamespace();sys.modules['pointnet2_ops']=module
easy=types.ModuleType('easydict');easy.EasyDict=dict;sys.modules['easydict']=easy
spec=importlib.util.spec_from_file_location('uni3d_point_source',p);official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
args=SimpleNamespace(pc_feat_dim=1024,embed_dim=1024,group_size=64,num_group=512,pc_encoder_dim=512,patch_dropout=0.)
class MetaGroup(torch.nn.Module):
 def forward(self,xyz,color):
  return torch.empty((1,512,64,3),device='meta'),torch.empty((1,512,3),device='meta'),torch.empty((1,512,64,6),device='meta')
start=time.monotonic()
with torch.device('meta'):
 backbone=timm.create_model('eva02_large_patch14_448',pretrained=False,drop_path_rate=0.)
 model=official.PointcloudEncoder(backbone,args).eval();model.group_divider=MetaGroup();output=model(torch.empty(1,10000,3),torch.empty(1,10000,3))
expected={'logit_scale': {'shape': [], 'dtype': 'torch.float32'}, **{'point_encoder.'+name:{'shape':list(value.shape),'dtype':str(value.dtype)} for name,value in model.state_dict().items()}}
(root/'reports/single19_uni3d_expected_keys.json').write_text(json.dumps({'source':'meta-constructed expected architecture only; not checkpoint metadata','timm_version':timm.__version__,'keys':expected},indent=2))
count=sum(p.numel() for p in model.parameters());used=sum(p.numel() for n,p in model.named_parameters() if not n.startswith(('visual.patch_embed.','visual.head.')) and n not in ['visual.cls_token','visual.pos_embed'])
torch.set_num_threads(2);torch.manual_seed(42);stem=official.Encoder(512).eval();x=torch.randn(1,8,64,6,requires_grad=True);y=stem(x);loss=y.square().mean();loss.backward()
report={'model':'BAAI/Uni3D:modelzoo/uni3d-l-no-lvis/model.pt','timm_version':timm.__version__,'meta_output_shape':list(output.shape),'registered_parameters':count,'estimated_used_parameters':used,'fp32_weight_grad_adam_bytes':used*16,'all_registered_fp32_adam_gib':count*16/2**30,'stem_cpu_output_shape':list(y.shape),'stem_input_grad_finite_nonzero':bool(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0),'stem_projection_grad_finite_nonzero':bool(torch.isfinite(stem.first_conv[0].weight.grad).all() and stem.first_conv[0].weight.grad.abs().sum()>0),'seconds':time.monotonic()-start,'GPU':False,'weights_downloaded':False,'limitations':['Meta grouping stub checks architecture shape only; real FPS extension and strict checkpoint loading not tested.','visual patch_embed/head/2D positional tensors are registered but bypassed by official point forward; do not accidentally optimize unused parameters.']}
(root/'reports/single19_uni3d_cpu_feasibility.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
