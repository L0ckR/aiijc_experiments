"""CPU-only preparation using cached real pool weights; no GPU/download/benchmark."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1'
import hashlib,json,time,resource,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from safetensors import safe_open
from src.dino_stat_net import DinoStatNet

BACKBONE='vit_so400m_patch16_siglip_384.v2_webli'
REVISION='5269a45a3c4b03a8efae511eac9bcacdf4bf55e9'

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 torch.set_num_threads(2);torch.manual_seed(42)
 source=Path('models_siglip2_bce_fold1_v1/fold_1.pt');saved=torch.load(source,map_location='cpu',weights_only=False)
 assert saved['fold']==1 and saved['seed']==42
 with torch.device('meta'):
  model=DinoStatNet(saved['geometry_dim'],image_size=384,pretrained=False,unfreeze_blocks=0,backbone=BACKBONE,unfreeze_pool=True)
 active=[n for n,p in model.backbone.named_parameters() if p.requires_grad]
 assert active and all(n.startswith('attn_pool.') for n in active)
 pool_count=sum(p.numel() for p in model.backbone.attn_pool.parameters());head_count=sum(p.numel() for p in model.head.parameters());backbone_count=sum(p.numel() for p in model.backbone.parameters())
 last4_count=sum(p.numel() for b in model.backbone.blocks[-4:] for p in b.parameters())+sum(p.numel() for p in model.backbone.norm.parameters())
 pool=model.backbone.attn_pool.to_empty(device='cpu');head=model.head.to_empty(device='cpu');head.load_state_dict(saved['model'])
 weightfile=Path.home()/'.cache/huggingface/hub'/('models--timm--'+BACKBONE)/'snapshots'/REVISION/'model.safetensors'
 reference=weightfile.parent.parent.parent/'refs/main'
 if reference.read_text().strip()!=REVISION:raise ValueError('Offline timm main ref differs from intended baseline revision')
 with safe_open(weightfile,framework='pt',device='cpu') as f:
  state={k[len('attn_pool.'):]:f.get_tensor(k) for k in f.keys() if k.startswith('attn_pool.')}
 pool.load_state_dict(state,strict=True)
 before={n:p.detach().clone() for n,p in pool.named_parameters()};head_before=head.class_weight.detach().clone()
 optimizer=torch.optim.AdamW([{'params':pool.parameters(),'lr':1e-5},{'params':head.parameters(),'lr':5e-5}],weight_decay=.01)
 # Synthetic final-token activations, six views ×64 tokens: gradient-path check only.
 tokens=torch.randn(6,64,1152);geometry=torch.zeros(1,saved['geometry_dim']);target=torch.zeros(1,11);target[0,-1]=1
 from src.frozen_view_head import metric_label_weights
 weights=metric_label_weights(torch.cat([target,1-target]))
 started=time.monotonic()
 for _ in range(2):
  optimizer.zero_grad(set_to_none=True);pooled=pool(tokens);desc=torch.cat([pooled,tokens.mean(1)],1).to(torch.float16).float().reshape(1,6,2304)
  loss=(torch.nn.functional.binary_cross_entropy_with_logits(head(desc,geometry),target,reduction='none')*weights).sum(1).mean()
  loss.backward()
  for n,p in pool.named_parameters():
   if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('Invalid real pool gradient '+n)
  if sum(float(p.grad.abs().sum()) for p in pool.parameters())==0:raise RuntimeError('Zero pool gradient')
  torch.nn.utils.clip_grad_norm_(list(pool.parameters())+list(head.parameters()),5);optimizer.step()
 updates={n:float((p.detach()-before[n]).abs().max()) for n,p in pool.named_parameters()}
 assert max(updates.values())>0 and not torch.equal(head_before,head.class_weight)
 files=[source,reference,Path(saved['cache'])/'config.json',Path('src/dino_stat_net.py'),Path('scripts/finetune_dinov2.py'),Path(__file__),Path('reports/single19_pool_fold1_independent/oof_image_fold_1.csv'),Path('reports/single19_metric_fold1_epoch1/oof_image_fold_1.csv')]
 report={'cpu_only':True,'synthetic_token_mathsmoke_not_benchmark':True,'tokens_shape':list(tokens.shape),'steps':2,'seconds':time.monotonic()-started,'loss':float(loss.detach()),'pool_parameter_updates':updates,'all_frozen_backbone_names_verified_on_meta':True,'trainable_backbone_names':active,'pool_parameters':pool_count,'head_parameters':head_count,'all_backbone_parameters':backbone_count,'last4_plus_norm_parameters_removed':last4_count,'pool_only_trainable_total':pool_count+head_count,'pool_last4_trainable_total':pool_count+head_count+last4_count,'minimum_fp32_parameter_gradient_adam_bytes':4*backbone_count+16*head_count+12*pool_count,'saved_training_state_reduction_bytes':12*last4_count,'peak_cpu_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'revision':REVISION,'source_sha256':{str(p):sha(p) for p in files},'note':'Full transformer was instantiated on meta, not executed. Real pretrained attention-pool tensors and real source head were executed on synthetic CPU tokens. GPU peak not measured.'}
 out=Path('reports/single19_pool_only_preparation.json');out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256','trainable_backbone_names','pool_parameter_updates']},indent=2))

if __name__=='__main__':main()
