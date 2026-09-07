"""Fixed matched visual LoRA depth screen, CPU warm start and GPU execution."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ['HF_HUB_OFFLINE']='1'
import argparse,copy,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch,timm
from torch import nn
from torch.utils.data import Dataset,DataLoader,TensorDataset
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import split_six_views
from src.frozen_view_head import FrozenViewHead
from src.dino_visual_lora import VisualLoRANet,install_visual_lora,reset_visual_lora
from src.pretrained_policy import require_open_weights
from huggingface_hub import try_to_load_from_cache
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from scripts.finetune_dinov2 import cache_transform
from sklearn.metrics import average_precision_score

def file_sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def validate_labels(ids,y,raw):
    if len(set(ids))!=len(ids) or not raw.index.is_unique:raise ValueError('Duplicate package/raw target IDs')
    actual=raw.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
    if not np.array_equal(actual,y) or not np.isin(actual,[0,1]).all():raise ValueError('Package targets differ from raw labels')

class ImageRows(Dataset):
    def __init__(self,indices,ids,geometry,targets,transform):self.indices=indices;self.ids=ids;self.g=geometry;self.y=targets;self.transform=transform
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        i=self.indices[k]
        with Image.open(Path('data/AIC_data/train')/(str(self.ids[i])+'.png')) as im:views=torch.stack([self.transform(v) for v in split_six_views(im.convert('RGB'))])
        return views,torch.from_numpy(self.g[i]),torch.from_numpy(self.y[i])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--warm-only',action='store_true');args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists() or (out/'smoke_results.json').exists():raise FileExistsError('Fresh output required')
    if cfg['epochs']!=1 or cfg['rank']!=4 or cfg['alpha']!=8 or cfg['adapter_learning_rate']!=1e-4 or cfg['head_learning_rate']!=1e-4:raise ValueError('Predeclared visual LoRA recipe changed')
    started=time.monotonic();torch.set_num_threads(2);seed=cfg['seed'];torch.manual_seed(seed);np.random.seed(seed)
    def write(name,obj):(out/name).write_text(json.dumps(obj,indent=2)+'\n')
    def deadline():
        if time.monotonic()-started>cfg['deadline_seconds']:raise TimeoutError('Fixed execution budget exhausted')
    d=np.load('reports/single19_sam_package/data.npz');ids=d['ids'];g=d['g'].astype(np.float32);y=d['y'].astype(np.float32);manifest=json.loads(Path(cfg['manifest']).read_text());assert ids.tolist()==sum([manifest['parts'][p]['ids'] for p in ['train','calibration','screen']],[])
    train=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);assert np.all(d['folds'][train]==2) and np.all(d['folds'][np.r_[cal,screen]]==1)
    validate_labels(ids,y,pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id'))
    if cfg['smoke_only']:train=train[:16]
    image_paths=[Path('data/AIC_data/train')/(str(ids[i])+'.png') for i in (train if cfg['smoke_only'] else np.arange(len(ids)))]
    if any(not path.is_file() for path in image_paths):raise FileNotFoundError('Missing actual image path')
    if args.warm_only and cfg['smoke_only']:raise ValueError('Warm-only mode requires full warm recipe')
    cache=Path(cfg['cache']);cc=json.loads((cache/'config.json').read_text());assert cc['size']==336 and cc['mean']==[.485,.456,.406] and cc['std']==[.229,.224,.225];assert cc['backbone']==cfg['backbone']
    cache_ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
    if not cache_ids.is_unique:raise ValueError('Duplicate cached descriptor IDs')
    pos=pd.Index(cache_ids).get_indexer(ids);assert pos.min()>=0;features=np.array(np.load(cache/'train.npy',mmap_mode='r')[pos],np.float32)
    revision=cfg['pretrained_revision'];weight_path=try_to_load_from_cache(f"timm/{cfg['backbone']}",'model.safetensors',revision=revision)
    if not isinstance(weight_path,str) or not Path(weight_path).is_file():raise FileNotFoundError('Pinned offline DINO checkpoint unavailable')
    source_paths=[args.config,__file__,'src/dino_visual_lora.py','src/frozen_view_head.py','src/data.py','src/pretrained_policy.py','scripts/finetune_dinov2.py',cfg['manifest'],'reports/single19_sam_package/data.npz','data/AIC_data/train.csv',str(cache/'config.json'),str(cache/'train_ids.csv'),str(cache/'train.npy')]
    provenance={'source_sha256':{str(path):file_sha(path) for path in source_paths},'pretrained_revision':revision,'pretrained_checkpoint':weight_path,'pretrained_checkpoint_sha256':file_sha(weight_path),'torch':torch.__version__,'timm':timm.__version__,'execution_arguments':vars(args)}
    write('provenance.json',provenance)
    train_order=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(seed)).numpy()]
    write('train_order.json',{'seed':seed,'item_ids':ids[train_order].tolist(),'row_count':len(train_order),'order_rule':'fixed torch.randperm(seed), identical for both arms'})
    # No model selection: warm head is fixed final epoch of original BCE screen recipe.
    head=FrozenViewHead(2048,g.shape[1]);positive=y[train].sum(0);pw=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1))).clamp(.75,6)
    optimizer=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01);epochs=1 if cfg['smoke_only'] else 8;scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    warm_loader=DataLoader(TensorDataset(torch.from_numpy(features[train]),torch.from_numpy(g[train]),torch.from_numpy(y[train])),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        head.train()
        for x,gg,yy in warm_loader:
            optimizer.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(head(x,gg),yy,pos_weight=pw);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5);optimizer.step()
        scheduler.step()
    warm=copy.deepcopy(head.state_dict());del optimizer
    models=Path(cfg['models']);models.mkdir(parents=True,exist_ok=True)
    cached_warm=None
    if not cfg['smoke_only']:
        torch.save({'model':warm,'seed':seed,'epochs':8,'geometry_source':'reports/single19_sam_package/data.npz','provenance':provenance},models/'warm_head.pt')
        head.eval()
        with torch.no_grad():cached_p=np.concatenate([head(torch.from_numpy(features[ix]),torch.from_numpy(g[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
        a,r,t,_=optimize_quality_blend(y[cal],cached_p[:500]);cached_pred=enforce_quality_consistency(cached_p[500:],a,r)>=t
        cached_warm={'arm':'cached_warm_cpu','metrics':competition_score(y[screen],cached_pred),'ap':{name:float(average_precision_score(y[screen,j],cached_p[500:,j])) for j,name in enumerate(TARGET_COLUMNS)},'note':'Cached FP16 features+CPU head; diagnostic, not exact GPU image-path control'}
        np.savez_compressed(out/'cached_warm_cpu.npz',ids=ids[1553:],labels=y[1553:],probabilities=cached_p,alpha=a,rule=r,thresholds=t)
        write('cached_warm_cpu.json',{'result':cached_warm,'provenance':provenance});print(json.dumps(cached_warm),flush=True)
        if args.warm_only:write('warm_results.json',{'complete':True,'warm_only':True,'result':cached_warm,'provenance':provenance,'seconds':time.monotonic()-started});return
    require_open_weights(cfg['backbone']);torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
    backbone=timm.create_model(cfg['backbone'],pretrained=True,num_classes=0,img_size=336,pretrained_cfg_overlay={'hf_hub_id':f"timm/{cfg['backbone']}@{revision}"});assert len(backbone.blocks)==24 and backbone.num_features==1024 and backbone.num_prefix_tokens==5
    install_visual_lora(backbone,rank=4,alpha=8);model=VisualLoRANet(backbone,head,True).cuda();pw=pw.cuda();transform=cache_transform(cc,normal_flip=False)
    def loader(indices,shuffle=False):return DataLoader(ImageRows(indices,ids,g,y,transform),batch_size=cfg['batch_size'] if shuffle else cfg['eval_batch_size'],shuffle=False,num_workers=2,pin_memory=True,generator=torch.Generator().manual_seed(seed))
    runs=[]
    def evaluate(arm):
        model.eval();pp=[]
        with torch.no_grad():
            count=0
            for x,gg,_ in loader(np.r_[cal,screen]):
                deadline();pp.append(model(x.cuda(),gg.cuda()).sigmoid().cpu().numpy());count+=len(x)
                if count%128<len(x) or count==len(cal)+len(screen):
                    progress={'arm':arm,'stage':'evaluate','rows':count,'total':len(cal)+len(screen),'seconds':time.monotonic()-started};write('progress.json',progress);print(json.dumps(progress),flush=True)
        p=np.concatenate(pp);a,r,t,_=optimize_quality_blend(y[cal],p[:500]);pred=enforce_quality_consistency(p[500:],a,r)>=t
        row={'arm':arm,'metrics':competition_score(y[screen],pred),'ap':{name:float(average_precision_score(y[screen,j],p[500:,j])) for j,name in enumerate(TARGET_COLUMNS)}}
        if arm=='warm':row['cached_vs_image_probability']={'mean_abs':float(np.abs(p-cached_p).mean()),'max_abs':float(np.abs(p-cached_p).max()),'note':'diagnostic before adaptertraining; different inferenceprecision/path'}
        runs.append(row);np.savez_compressed(out/f'{arm}.npz',ids=ids[1553:],labels=y[1553:],probabilities=p,alpha=a,rule=r,thresholds=t);write('results.json',{'complete':False,'runs':runs,'cached_warm_cpu':cached_warm,'provenance':provenance});print(json.dumps(row),flush=True)
    reset_visual_lora(model.backbone,'off',seed)
    if not cfg['smoke_only']:evaluate('warm')
    smoke=[]
    for arm in ['last4','all']:
        deadline();reset_visual_lora(model.backbone,arm,seed);model.head.load_state_dict(warm);torch.manual_seed(seed);model.train();params=[p for p in model.parameters() if p.requires_grad];backparams=[p for p in model.backbone.parameters() if p.requires_grad]
        opt=torch.optim.AdamW([{'params':backparams,'lr':1e-4},{'params':model.head.parameters(),'lr':1e-4}],weight_decay=.01);train_loader=loader(train_order,True);total=len(train_loader);history=[];arm_start=time.monotonic();opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
        for step,(x,gg,yy) in enumerate(train_loader):
            deadline();begin=time.monotonic();group_start=(step//cfg['accumulation'])*cfg['accumulation'];group_end=min(group_start+cfg['accumulation'],total);group_rows=min(len(train),group_end*cfg['batch_size'])-group_start*cfg['batch_size']
            logits=model(x.cuda(),gg.cuda());loss=nn.functional.binary_cross_entropy_with_logits(logits,yy.cuda(),pos_weight=pw)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite supervised loss')
            (loss*len(x)/group_rows).backward()
            if (step+1)%cfg['accumulation']==0 or step+1==total:
                norm=float(nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True))
                if any(p.grad is not None for p in model.backbone.parameters() if not p.requires_grad):raise ValueError('Frozen backbone gradient')
                opt.step();opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize();history.append({'step':step+1,'rows':len(x),'loss':float(loss.detach()),'seconds':time.monotonic()-begin,'warmup':step<cfg['accumulation']})
            if step%64==0:progress={'arm':arm,'stage':'train','rows':min((step+1)*cfg['batch_size'],len(train)),'seconds':time.monotonic()-started,'loss':history[-1]['loss']};write('progress.json',progress);print(json.dumps(progress),flush=True)
        if sum(x['rows'] for x in history)!=len(train):raise ValueError('Incomplete training pass')
        arm_seconds=time.monotonic()-arm_start;write(f'train_{arm}.json',{'history':history,'seconds':arm_seconds,'adapter_parameters':sum(p.numel() for p in backparams),'optimizer_steps':math.ceil(total/cfg['accumulation']),'row_count':len(train_order),'train_order_sha256':file_sha(out/'train_order.json'),'provenance':provenance})
        if cfg['smoke_only']:
            model.eval();begin=time.monotonic()
            with torch.no_grad():
                for x,gg,_ in loader(train):model(x.cuda(),gg.cuda())
            torch.cuda.synchronize();smoke.append({'arm':arm,'rows':len(train),'training_seconds':arm_seconds,'inference_seconds':time.monotonic()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'trainable_adapter_parameters':sum(p.numel() for p in backparams),'measured_microstep_seconds_median':float(np.median([h['seconds'] for h in history if not h['warmup']])),'warmup_microsteps':cfg['accumulation'],'measured_microsteps':len(history)-cfg['accumulation']})
        else:
            torch.save({'adapter':{n:p.detach().cpu() for n,p in model.backbone.named_parameters() if p.requires_grad},'head':copy.deepcopy(model.head.state_dict()),'config':cfg},models/f'{arm}.pt');evaluate(arm)
        del opt
    if cfg['smoke_only']:write('smoke_results.json',{'feasibility_only':True,'train_rows':16,'held_rows_used':0,'runs':smoke,'seconds':time.monotonic()-started,'provenance':provenance,'train_order_sha256':file_sha(out/'train_order.json')})
    else:
        lookup={r['arm']:r for r in runs};candidate=lookup['all'];gate=all(candidate['metrics']['score']-lookup[c]['metrics']['score']>=.15 and candidate['ap']['OUTPUT:quality']>lookup[c]['ap']['OUTPUT:quality'] for c in ['warm','last4']);write('results.json',{'complete':True,'runs':runs,'advance_seed43':gate,'gate':'all score >= +.15 versus warm and last4 AND qualityAP higher than both; noHPO','seconds':time.monotonic()-started,'cached_warm_cpu':cached_warm,'provenance':provenance,'train_order_sha256':file_sha(out/'train_order.json')})
if __name__=='__main__':main()
