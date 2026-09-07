"""Matched head-only extra-epoch control for the visual-LoRA depth screen."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1'
import argparse,json,time,hashlib,math,sys
from pathlib import Path
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from torch import nn
from torch.utils.data import Dataset,DataLoader
from huggingface_hub import try_to_load_from_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.data import split_six_views
from src.frozen_view_head import FrozenViewHead
from src.visual_lora import VisualLoRANet,install_visual_lora,reset_visual_lora
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from scripts.finetune_dinov2 import cache_transform
from src.pretrained_policy import require_open_weights

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Rows(Dataset):
 def __init__(self,ix,ids,g,y,tf):self.ix=ix;self.ids=ids;self.g=g;self.y=y;self.tf=tf
 def __len__(self):return len(self.ix)
 def __getitem__(self,k):
  i=self.ix[k]
  with Image.open(Path('data/AIC_data/train')/(str(self.ids[i])+'.png')) as im:x=torch.stack([self.tf(v) for v in split_six_views(im.convert('RGB'))])
  return x,torch.from_numpy(self.g[i]),torch.from_numpy(self.y[i])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();cfg=json.load(open(a.config));D=Path(cfg['output'])
 if (D/'results.json').exists():raise FileExistsError('fresh run required')
 if (cfg['batch_size'],cfg['accumulation'],cfg['optimizer_steps'],cfg['head_learning_rate'])!=(1,4,389,1e-4):raise ValueError('protocol changed')
 started=time.monotonic();torch.set_num_threads(2);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
 def check():
  if time.monotonic()-started>cfg['deadline_seconds']:raise TimeoutError('deadline')
 data=np.load(cfg['package']);ids=data['ids'].astype(str);g=data['g'].astype(np.float32);y=data['y'].astype(np.float32);manifest=json.load(open(cfg['manifest']));expected=sum([manifest['parts'][x]['ids'] for x in ['train','calibration','screen']],[])
 if ids.tolist()!=expected or not np.array_equal(y,pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.float32)):raise ValueError('ID/label mismatch')
 tr=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);order_ids=json.load(open(cfg['train_order']))['item_ids'];lookup=pd.Series(np.arange(len(ids)),index=ids);order=lookup.loc[order_ids].to_numpy()
 if set(order)!=set(tr) or len(order)!=1553:raise ValueError('train order mismatch')
 cc=json.load(open(Path(cfg['cache'])/'config.json'));assert cc['mean']==[.5]*3 and cc['std']==[.5]*3 and cc['size']==384
 rev=cfg['pretrained_revision'];wp=try_to_load_from_cache(f"timm/{cfg['backbone']}",'model.safetensors',revision=rev)
 if not isinstance(wp,str):raise FileNotFoundError('pinned checkpoint')
 require_open_weights(cfg['backbone'])
 provenance={'pretrained_checkpoint':wp,'pretrained_checkpoint_sha256':sha(wp),'source_sha256':{p:sha(p) for p in [a.config,cfg['warm_checkpoint'],cfg['train_order'],cfg['package'],cfg['manifest'],__file__,'src/visual_lora.py','src/frozen_view_head.py','src/data.py','src/pretrained_policy.py','scripts/finetune_dinov2.py',str(Path(cfg['cache'])/'config.json'),str(Path(cfg['cache'])/'train.npy'),str(Path(cfg['cache'])/'train_ids.csv')]},'torch':torch.__version__,'timm':timm.__version__}
 (D/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 backbone=timm.create_model(cfg['backbone'],pretrained=True,num_classes=0,img_size=384,pretrained_cfg_overlay={'hf_hub_id':f"timm/{cfg['backbone']}@{rev}"});install_visual_lora(backbone,4,8);reset_visual_lora(backbone,'off',cfg['seed'])
 head=FrozenViewHead(2304,g.shape[1]);warm=torch.load(cfg['warm_checkpoint'],map_location='cpu',weights_only=False);head.load_state_dict(warm['model']);torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction']);model=VisualLoRANet(backbone,head,True).cuda();tf=cache_transform(cc,False)
 if any(p.requires_grad for p in model.backbone.parameters()):raise ValueError('backbone trainable')
 def loader(ix):return DataLoader(Rows(ix,ids,g,y,tf),batch_size=cfg['batch_size'] if len(ix)==1553 else cfg['eval_batch_size'],shuffle=False,num_workers=2,pin_memory=True,generator=torch.Generator().manual_seed(cfg['seed']))
 def evaluate(name):
  model.eval();ps=[];count=0
  with torch.no_grad():
   for x,gg,_ in loader(np.r_[cal,screen]):
    check();ps.append(model(x.cuda(),gg.cuda()).sigmoid().cpu().numpy());count+=len(x)
    if count%128<len(x) or count==1521:(D/'progress.json').write_text(json.dumps({'stage':'evaluate','arm':name,'rows':count,'total':1521,'seconds':time.monotonic()-started})+'\n')
  p=np.concatenate(ps);alpha,rule,t,_=optimize_quality_blend(y[cal],p[:500]);pred=enforce_quality_consistency(p[500:],alpha,rule)>=t;np.savez_compressed(D/f'{name}.npz',ids=ids[1553:],labels=y[1553:],probabilities=p,alpha=alpha,rule=rule,thresholds=t)
  return {'arm':name,'metrics':competition_score(y[screen],pred),'alpha':alpha,'rule':rule,'thresholds':t.tolist()}
 warm_result=evaluate('warm_replay');depth_warm=np.load(Path(cfg['depth_report'])/'warm.npz');warm_parity={'max_abs_probability':float(np.abs(np.load(D/'warm_replay.npz')['probabilities']-depth_warm['probabilities']).max()),'ids_exact':bool(np.array_equal(depth_warm['ids'].astype(str),ids[1553:])),'labels_exact':bool(np.array_equal(depth_warm['labels'],y[1553:]))}
 if warm_parity!={'max_abs_probability':0.0,'ids_exact':True,'labels_exact':True}:raise ValueError(f'Warm parity failed: {warm_parity}')
 torch.manual_seed(cfg['seed']);model.train();positive=y[tr].sum(0);pw=torch.from_numpy(np.sqrt((len(tr)-positive)/np.maximum(positive,1))).clamp(.75,6).cuda();opt=torch.optim.AdamW(model.head.parameters(),lr=cfg['head_learning_rate'],weight_decay=cfg['weight_decay']);total=len(order);opt.zero_grad(set_to_none=True);steps=0
 for i,(x,gg,yy) in enumerate(loader(order)):
  check();gs=(i//cfg['accumulation'])*cfg['accumulation'];ge=min(gs+cfg['accumulation'],total);rows=ge-gs;loss=nn.functional.binary_cross_entropy_with_logits(model(x.cuda(),gg.cuda()),yy.cuda(),pos_weight=pw)
  if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
  (loss/rows).backward()
  if (i+1)%cfg['accumulation']==0 or i+1==total:
   norm=float(nn.utils.clip_grad_norm_(model.head.parameters(),5,error_if_nonfinite=True));opt.step();opt.zero_grad(set_to_none=True);steps+=1
  if i%64==0:(D/'progress.json').write_text(json.dumps({'stage':'train','rows':i+1,'total':total,'loss':float(loss.detach()),'optimizer_steps':steps,'seconds':time.monotonic()-started})+'\n')
 if steps!=cfg['optimizer_steps'] or any(p.grad is not None for p in model.backbone.parameters()):raise ValueError('optimizer/freeze contract')
 models=Path(cfg['models']);models.mkdir(parents=True,exist_ok=True);torch.save({'head':model.head.state_dict(),'warm_checkpoint_sha256':sha(cfg['warm_checkpoint']),'train_order_sha256':sha(cfg['train_order']),'optimizer_steps':steps,'config':cfg},models/'head_only.pt');head_result=evaluate('head_only')
 comparisons={}
 for name in ['warm','last4','all']:
  path=Path(cfg['depth_report'])/f'{name}.npz'
  if path.exists():
   z=np.load(path);pred=enforce_quality_consistency(z['probabilities'][500:],float(z['alpha']),str(z['rule']))>=z['thresholds'];m=competition_score(z['labels'][500:],pred);comparisons[name]={'metrics':m,'head_only_delta':head_result['metrics']['score']-m['score']}
 result={'complete':True,'warm_replay':warm_result,'warm_probability_parity':warm_parity,'head_only':head_result,'comparisons':comparisons,'optimizer_steps':steps,'backbone_trainable_parameters':0,'head_trainable_parameters':sum(p.numel() for p in model.head.parameters()),'seconds':time.monotonic()-started,'provenance':provenance}
 (D/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
