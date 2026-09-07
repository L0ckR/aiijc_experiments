"""CPU fixed-screen paired head for completed task-conditioned VLM feature caches."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import average_precision_score
sys.path.insert(0,str(Path.cwd()))
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency

class ConditionedHead(FrozenViewHead):
    def __init__(self,geometry_dim,feature_width=2560):
        super().__init__(2304,geometry_dim+128)
        # The three feature slots have distinct meanings; preserve their order.
        self.semantic=nn.Sequential(nn.Flatten(),nn.LayerNorm(3*feature_width),nn.Linear(3*feature_width,128),nn.GELU())
    def forward(self,views,geometry,semantic):
        return super().forward(views,torch.cat([geometry,self.semantic(semantic)],1))

class StandaloneHead(nn.Module):
    def __init__(self,geometry_dim,feature_width=2560):
        super().__init__()
        self.semantic=nn.Sequential(nn.Flatten(),nn.LayerNorm(3*feature_width),nn.Linear(3*feature_width,256),nn.GELU())
        self.geometry=nn.Sequential(nn.LayerNorm(geometry_dim),nn.Linear(geometry_dim,128),nn.GELU())
        self.head=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.35),nn.Linear(384,512),nn.GELU(),nn.Dropout(.35),nn.Linear(512,11))
    def forward(self,views,geometry,semantic):
        return self.head(torch.cat([self.semantic(semantic),self.geometry(geometry)],1))

class BaselineHead(FrozenViewHead):
    def forward(self,views,geometry,semantic):return super().forward(views,geometry)

def validate_cache(cache,ids,features_name,ids_name,feature_width=2560):
    sentinel=cache/'complete.json'
    if not sentinel.exists():raise ValueError('Completed cache sentinel required; partial extraction cannot train')
    metadata=json.loads(sentinel.read_text())
    if metadata.get('rows')!=len(ids):raise ValueError('Cache sentinel rows must equal fixed3074')
    if metadata.get('complete') is False or metadata.get('complete_fixed_screen') is False:raise ValueError('Explicit incomplete cache')
    source=pd.read_csv(cache/ids_name,dtype={'item_id':str}).item_id
    if len(source)!=len(ids) or not source.is_unique or set(source)!=set(ids):raise ValueError('Cache IDs must cover exact fixed screen once')
    raw=np.load(cache/features_name,mmap_mode='r',allow_pickle=False)
    if raw.shape!=(len(ids),3,feature_width):raise ValueError('Expected shape N×3×feature_width')
    order=pd.Index(source).get_indexer(ids)
    raw=np.array(raw[order],dtype=np.float32)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite VLM features')
    if np.any(np.max(np.abs(raw),axis=(1,2))==0):raise ValueError('All-zero VLM row indicates incomplete extraction')
    return raw,metadata

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--cache',required=True);ap.add_argument('--features',default='features.npy');ap.add_argument('--ids',default='ids.csv');ap.add_argument('--output',required=True);ap.add_argument('--models',required=True);args=ap.parse_args()
    declared=json.loads(Path(args.config).read_text()); assert declared['feature_width']==2560
    feature_width=declared['feature_width']
    torch.set_num_threads(2);out=Path(args.output);models=Path(args.models)
    if (out/'results.json').exists():raise FileExistsError('Refuse overwrite measured run')
    package=np.load('reports/single19_sam_package/data.npz',allow_pickle=False);ids=package['ids'];geometry=package['g'].astype(np.float32);labels=package['y'].astype(np.float32)
    manifest_path=Path('reports/single19_metric_rank_control/manifest.json');manifest=json.loads(manifest_path.read_text());assert ids.tolist()==sum([manifest['parts'][x]['ids'] for x in ('train','calibration','screen')],[])
    train=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);assert len(ids)==3074
    assert np.all(package['folds'][train]==2) and np.all(package['folds'][np.r_[cal,screen]]==1)
    raw,metadata=validate_cache(Path(args.cache),ids,args.features,args.ids,feature_width)
    mean=raw[train].mean(0);std=raw[train].std(0).clip(1e-5);features=np.clip((raw-mean)/std,-8,8).astype(np.float32)
    base=Path('data/siglip2_so400m384');positions=pd.Index(pd.read_csv(base/'train_ids.csv').item_id).get_indexer(ids);assert positions.min()>=0
    views=np.array(np.load(base/'train.npy',mmap_mode='r')[positions],dtype=np.float32);assert views.shape==(3074,6,2304)
    out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
    config={'arguments':vars(args),'arms':['baseline','zero','conditioned','standalone'],'epochs':8,'seeds':[42,43],'batch_size':64,'learning_rate':.0005,'weight_decay':.01,'metric_loss':True,'cache_metadata':metadata,'split_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),'feature_semantics':'ordered three slots, not interchangeable camera views','normalization':'train-only per-slot/per-channel mean/std, clip8','device':'CPU2threads','selection':'fixed final epoch; calibration-only thresholds; reused development screen'}
    (out/'runtime_config.json').write_text(json.dumps(config,indent=2)+'\n');np.savez_compressed(out/'normalization.npz',mean=mean,std=std)
    yt=torch.from_numpy(labels[train]);positive=yt.sum(0);pw=((len(train)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(yt);runs=[];start=time.monotonic()
    for seed in config['seeds']:
        for arm in config['arms']:
            torch.manual_seed(seed);np.random.seed(seed)
            model=BaselineHead(2304,geometry.shape[1]) if arm=='baseline' else StandaloneHead(geometry.shape[1],feature_width) if arm=='standalone' else ConditionedHead(geometry.shape[1],feature_width)
            initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            semantic=np.zeros_like(features) if arm=='zero' else features
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
            loader=DataLoader(TensorDataset(torch.from_numpy(views[train]),torch.from_numpy(geometry[train]),torch.from_numpy(semantic[train]),yt),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));losses=[]
            for epoch in range(8):
                model.train();loss_epoch=[]
                for v,g,f,y in loader:
                    optimizer.zero_grad(set_to_none=True);logits=model(v,g,f);loss=(nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=pw,reduction='none')*lw).sum(1).mean();assert torch.isfinite(loss)
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();loss_epoch.append(float(loss.detach()))
                scheduler.step();losses.append(float(np.mean(loss_epoch)));print(json.dumps({'arm':arm,'seed':seed,'epoch':epoch+1,'loss':losses[-1]}),flush=True)
            model.eval()
            with torch.inference_mode():p=np.concatenate([model(torch.from_numpy(views[ix]),torch.from_numpy(geometry[ix]),torch.from_numpy(semantic[ix])).sigmoid().numpy() for ix in np.array_split(np.r_[cal,screen],25)])
            alpha,rule,thresholds,_=optimize_quality_blend(labels[cal],p[:len(cal)]);binary=enforce_quality_consistency(p[len(cal):],alpha,rule)>=thresholds
            row={'arm':arm,'seed':seed,'metrics':competition_score(labels[screen],binary),'ap':{name:float(average_precision_score(labels[screen,j],p[len(cal):,j])) for j,name in enumerate(TARGET_COLUMNS)},'initial_sha256':initial,'train_loss':losses};runs.append(row)
            np.savez_compressed(out/f'{arm}_{seed}.npz',ids=ids[1553:],labels=labels[1553:],probabilities=p,alpha=alpha,rule=rule,thresholds=thresholds)
            torch.save({'model':model.state_dict(),'feature_mean':mean,'feature_std':std,'arm':arm,'seed':seed,'alpha':alpha,'rule':rule,'thresholds':thresholds,'cache':args.cache},models/f'{arm}_{seed}.pt')
            (out/'results.json').write_text(json.dumps({'complete':False,'runs':runs},indent=2)+'\n');print(json.dumps({k:v for k,v in row.items() if k not in ['train_loss','ap']}),flush=True)
    lookup={(x['arm'],x['seed']):x for x in runs}
    assert all(lookup['zero',s]['initial_sha256']==lookup['conditioned',s]['initial_sha256'] for s in [42,43])
    result={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),'complete':True,'runs':runs,'paired_delta':[lookup['conditioned',s]['metrics']['score']-lookup['zero',s]['metrics']['score'] for s in [42,43]],'seconds':time.monotonic()-start}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='runs'}),flush=True)
if __name__=='__main__':main()
