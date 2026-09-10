"""Two resource-only dense block-depth arms on the same16train samples."""
import argparse,gc,hashlib,json,resource,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from PIL import Image
from src.dino_stat_net_v2 import DinoStatNetV2
from src.data import split_six_views
from src.tabular_pipeline import assemble,cleaned_geometry
from src.precision_contract import training_precision_contract,apply_precision_contract
from scripts.nested_seven_gpu_producer_v2 import load_external,read_fit_labels
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.train_v2 import seed_everything
from timm.layers import set_reentrant_ckpt

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def headsha(model):
 h=hashlib.sha256()
 for k,v in model.head.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def main(c):
 out=Path(c['output']);out.mkdir(exist_ok=False)
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 torch.set_num_threads(2);set_reentrant_ckpt(False);ids=c['sample_ids'];y=read_fit_labels(c['labels'],ids)
 from scripts.train_dino_dense_depth_large import split_ids
 from scripts.refit_seven_gpu_producer import fit_geometry_frame
 tr,cal,held=split_ids(c);assert set(ids).issubset(tr)
 gfull,sc=fit_geometry_frame(cleaned_geometry(assemble(Path('data/AIC_data'),'train')[0]).loc[:,json.loads(Path(c['geometry_schema']).read_text())['columns']],tr,cal+held,'all_cleaned_fit_only')
 pos={i:j for j,i in enumerate(tr+cal+held)};g=gfull[[pos[i] for i in ids]];assert g.shape==(16,766)
 transform=cache_transform(json.loads(Path(c['cache_config']).read_text()));images=torch.stack([torch.stack([transform(v) for v in split_six_views(Image.open(Path(c['image_root'])/(i+'.png')).convert('RGB'))]) for i in ids]);target=torch.from_numpy(y);geo=torch.from_numpy(g);pw=torch.from_numpy(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32)).cuda();criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw);records=[];init=None;start=time.monotonic()
 for depth in [4,12]:
  seed_everything(c['seed']);apply_precision_contract(training_precision_contract());model=DinoStatNetV2(766,336,pretrained=False,unfreeze_blocks=depth,backbone=c['recipe']['backbone']);load_external(model.backbone,c['recipe']);hs=headsha(model)
  if init is None:init=hs
  assert hs==init;model.backbone.set_grad_checkpointing(True);model=model.cuda();model.train();model.backbone.eval();opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},{'params':model.head.parameters(),'lr':5e-5}],weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=c['grad_scale']);torch.cuda.reset_peak_memory_stats();tick=time.monotonic();steps=[];opt.zero_grad(set_to_none=True)
  for window in range(2):
   ws=time.monotonic();losses=[]
   for k in range(4):
    idx=slice(window*8+k*2,window*8+k*2+2);loss=criterion(model(images[idx].cuda(),geo[idx].cuda()),target[idx].cuda());assert torch.isfinite(loss);scaler.scale(loss*2/8).backward();losses.append(float(loss.detach()))
   scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(norm) and norm>0,'Nonfinite/zero gradient';before=next(model.head.parameters()).detach().clone();oldscale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=oldscale,'Skipped optimizer update';delta=float((next(model.head.parameters()).detach()-before).abs().max());assert delta>0
   torch.cuda.synchronize();steps.append({'seconds':time.monotonic()-ws,'loss_mean':float(np.mean(losses)),'unclipped_grad_norm':float(norm),'head_parameter_max_update':delta});opt.zero_grad(set_to_none=True)
  peak=torch.cuda.max_memory_allocated();rec={'depth':depth,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'trainable_backbone_parameters':sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),'peak_allocated_bytes':peak,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'within8GiB':peak<=c['max_vram_bytes'],'seconds':time.monotonic()-tick,'steps':steps,'head_initial_sha256':hs,'checkpointing':True,'checkpoint_use_reentrant':False,'geometry_dim':766};records.append(rec);(out/'partial_results.json').write_text(json.dumps(records,indent=2));print(json.dumps(rec),flush=True);assert rec['within8GiB'],'Resource memory cap';del model,opt,scaler,before;gc.collect();torch.cuda.empty_cache()
 r={'status':'passed','resource_only':True,'rows':16,'validation_labels_read':False,'training_labels_only':True,'records':records,'seconds':time.monotonic()-start,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision_contract':training_precision_contract(),'input_sha256':c['input_sha256'],'notes':'Fresh identical random head; no40epochwarm. New5461 train-only scaler, fresh random head; resource is not the40epochwarm training. Blocks4vs12+norm trained; patch/position embeddings frozen in BOTH. Two successful updates perarm on16train; no score/fulltraining.'};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);c=json.loads(Path(p.parse_args().config).read_text())
 if Path(c['output']).exists():raise RuntimeError('Fresh resource output required; preserve prior attempts')
 try:main(c)
 except BaseException as e:
  Path(c['output']).mkdir(exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'status':'resource_failed','error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
