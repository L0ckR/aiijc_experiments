"""Matched joint spatial/global SigLIP head: frozen versus last4 visual LoRA."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1'
import argparse,copy,json,time,sys,hashlib,traceback
from pathlib import Path
import numpy as np,pandas as pd,torch,timm
from torch import nn
from torch.utils.data import Dataset,DataLoader,TensorDataset
from torchvision.transforms import v2,InterpolationMode
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import split_six_views
from src.single19_dense import SingleDenseHead
from src.spatial_visual_lora import SpatialVisualLoRANet
from src.visual_lora import VisualLoRANet,install_visual_lora,reset_visual_lora
from src.normal_reflection import flip_normalized_foreground
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from sklearn.metrics import average_precision_score,f1_score

MODES=('off','last4')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def reflect_pixels(x,mode):
 if mode=='none':return x
 y=x.flip(-1).clone()
 if mode=='legacy':y[0]=255-y[0]
 elif mode=='foreground':y[0]=torch.where((y<245).any(0),255-y[0],y[0])
 else:raise ValueError(mode)
 return y
class Images(Dataset):
 def __init__(self,indices,ids,g,y,root,mode,seed):self.ix=indices;self.ids=ids;self.g=g;self.y=y;self.root=root;self.mode=mode;self.seed=seed;self.resize=v2.Resize((384,384),interpolation=InterpolationMode.BICUBIC,antialias=True)
 def __len__(self):return len(self.ix)
 def __getitem__(self,k):
  i=int(self.ix[k]);views=[]
  with Image.open(self.root/(str(self.ids[i])+'.png')) as im:
   for j,v in enumerate(split_six_views(im.convert('RGB'))):
    x=self.resize(v2.ToImage()(v));coin=np.random.default_rng(self.seed+i*10007+j).random()<.5
    if coin:x=reflect_pixels(x,self.mode)
    views.append(x.float()/127.5-1)
  return torch.stack(views),torch.from_numpy(self.g[i]),torch.from_numpy(self.y[i])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);assert not (out/'results.json').exists();torch.set_num_threads(2)
 assert c['epochs']==1 and c['rank']==4 and c['alpha']==8 and c['size']==384
 for p,h in c['source_hashes'].items():assert sha(p)==h,p
 started=time.monotonic()
 def deadline():
  if time.monotonic()-started>c['deadline_seconds']:raise TimeoutError('Declared runtime budget')
 def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n')
 m=json.loads(Path(c['manifest']).read_text());ids=np.asarray(sum([m['parts'][p]['ids'] for p in ['train','calibration','screen']],[]));assert len(set(ids))==3074
 raw=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');assert raw.index.is_unique;y=raw.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 train=np.arange(16 if c['smoke_only'] else 1553);evalix=train if c['smoke_only'] else np.arange(1553,3074)
 gf=pd.read_csv(c['geometry'],dtype={'item_id':str}).set_index('item_id');assert gf.index.is_unique;names=[n for n in gf if n!='feature_error'];g=gf.loc[ids,names].replace([np.inf,-np.inf],np.nan).to_numpy(np.float64);median=np.nan_to_num(np.nanmedian(g[train],axis=0),nan=0);g=np.where(np.isfinite(g),g,median);mean=g[train].mean(0);std=g[train].std(0).clip(1e-6);g=((g-mean)/std).astype(np.float32);assert np.isfinite(g).all()
 save('geometry_scaler.json',{'names':names,'median':median.tolist(),'mean':mean.tolist(),'std':std.tolist(),'train_ids':ids[train].tolist()})
 root=Path(c['image_root']);assert all((root/(item+'.png')).is_file() for item in ids[np.r_[train,evalix]])
 cache=Path(c['dense_cache']);ci=pd.read_csv(cache/'ids.csv').item_id;assert ci.is_unique;pos=pd.Index(ci).get_indexer(ids);assert pos.min()>=0
 cached=np.asarray(np.load(cache/'global.npy',mmap_mode='r')[pos[train]],np.float32);dense=np.asarray(np.load(cache/'spatial.npy',mmap_mode='r')[pos[train]],np.float32);occupancy=np.asarray(np.load(cache/'occupancy.npy',mmap_mode='r')[pos[train]],np.float32)
 assert cached.shape==(len(train),6,2304) and dense.shape==(len(train),6,64,1152) and occupancy.shape==(len(train),6,64)
 torch.cuda.set_per_process_memory_fraction(.65)
 backbone=timm.create_model(c['backbone'],pretrained=False,num_classes=0,img_size=384)
 from timm.models import load_checkpoint
 load_checkpoint(backbone,c['weight_path'],strict=True);assert len(backbone.blocks)==27
 install_visual_lora(backbone,4,8);results=[];models=Path(c['models']);models.mkdir(parents=True,exist_ok=True)
 for seed in c['seeds']:
  torch.manual_seed(seed);head=SingleDenseHead(2304,g.shape[1],1152);positive=y[train].sum(0);pw=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1)).clip(.75,6).astype(np.float32));opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.01);warm_epochs=1 if c['smoke_only'] else 8;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,warm_epochs)
  warmloader=DataLoader(TensorDataset(torch.from_numpy(cached),torch.from_numpy(g[train]),torch.from_numpy(dense),torch.from_numpy(occupancy),torch.from_numpy(y[train])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
  for epoch in range(warm_epochs):
   head.train()
   for x,gg,dd,oo,yy in warmloader:
    opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(head(x,gg,dd,oo),yy,pos_weight=pw);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
   sch.step()
  warm=copy.deepcopy(head.state_dict());del opt
  warmhash=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in warm.values())).hexdigest()
  if not c['smoke_only']:torch.save({'head':warm,'train_ids':ids[train].tolist(),'seed':seed},models/f'warm_{seed}.pt')
  model=SpatialVisualLoRANet(backbone,head,True).cuda();order=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(seed)).numpy()]
  save(f'train_order_{seed}.json',{'item_id':ids[order].tolist(),'seed':seed})
  def loader(ix,mode,batch):return DataLoader(Images(ix,ids,g,y,root,mode,seed),batch_size=batch,num_workers=2,shuffle=False,pin_memory=True,generator=torch.Generator().manual_seed(seed))
  for mode in MODES:
   reset_visual_lora(backbone,mode,seed);head.load_state_dict(warm);model.train();torch.manual_seed(seed);params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=.0001,weight_decay=.01);opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();began=time.monotonic();hist=[];ld=loader(order,'none',c['batch_size'])
   for step,(x,gg,yy) in enumerate(ld):
    deadline();lo=(step//c['accumulation'])*c['accumulation']*c['batch_size'];hi=min(lo+c['accumulation']*c['batch_size'],len(train));logits=model(x.cuda(),gg.cuda());loss=nn.functional.binary_cross_entropy_with_logits(logits,yy.cuda(),pos_weight=pw.cuda());assert torch.isfinite(loss);(loss*len(x)/(hi-lo)).backward()
    if (step+1)%c['accumulation']==0 or step+1==len(ld):nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
    hist.append(float(loss.detach()))
    if step%64==0:print(json.dumps({'seed':seed,'train_mode':mode,'rows':min((step+1)*c['batch_size'],len(train)),'seconds':time.monotonic()-started}),flush=True)
   training_seconds=time.monotonic()-began;model.eval();raws=[];began=time.monotonic()
   with torch.inference_mode():
    for step,(x,gg,_) in enumerate(loader(evalix,'none',c['eval_batch_size'])):
     deadline();raws.append(model(x.cuda(),gg.cuda()).sigmoid().cpu().numpy())
     if step%64==0:print(json.dumps({'inference':mode,'seed':seed,'rows':step*c['eval_batch_size'],'seconds':time.monotonic()-started}),flush=True)
   p=np.concatenate(raws);assert np.isfinite(p).all();record={'seed':seed,'scope':mode,'warm_state_sha256':warmhash,'train_rows':len(train),'training_seconds':training_seconds,'inference_seconds':time.monotonic()-began,'peak_bytes':torch.cuda.max_memory_allocated(),'mean_train_loss':float(np.mean(hist))}
   if not c['smoke_only']:
    torch.save({'adapter':{n:v.detach().cpu() for n,v in backbone.named_parameters() if v.requires_grad},'head':copy.deepcopy(head.state_dict()),'training_ids':ids[train].tolist(),'scope':mode,'seed':seed,'config':c},models/f'{mode}_{seed}.pt')
    recipe=fit_block_calibration_v2(y[1553:2053],p[:500],p[:500,:10]);b=apply_block_calibration_v2(p[500:],p[500:,:10],recipe);record.update({'metrics':competition_score(y[2053:],b),'AP':dict(zip(TARGET_COLUMNS,[float(average_precision_score(y[2053:,j],p[500:,j])) for j in range(11)])),'F1':dict(zip(TARGET_COLUMNS,[float(f1_score(y[2053:,j],b[:,j],zero_division=0)) for j in range(11)])),'calibration':recipe});np.savez_compressed(out/f'{mode}_{seed}.npz',item_id=ids[1553:],probabilities=p,screen_binary=b)
   results.append(record)
   save('progress.json',{'runs':results,'seconds':time.monotonic()-started});del opt
  backbone.cpu();head.cpu();del model
 for p,h in c['source_hashes'].items():assert sha(p)==h,p
 save('results.json',{'status':'completed','resource_only':c['smoke_only'],'runs':results,'seconds':time.monotonic()-started,'runner_sha256':sha(__file__),'config_sha256':sha(a.config),'source_hashes':c['source_hashes'],'note':'Fixed1epoch, no reflection/TTA. Frozen versus last4 LoRA both update identical joint spatial-global heads; shared8epoch train-only warm start from historic half cache. Reused screen, seeds not independent datasets.'})
if __name__=='__main__':
 try:main()
 except Exception as error:
  config=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(config['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'error':str(error),'traceback':traceback.format_exc()},indent=2));raise

