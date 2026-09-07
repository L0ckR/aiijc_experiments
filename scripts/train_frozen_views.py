"""Single DINOv2 + geometry model; image encoding cached, never target-encoded."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from src.frozen_view_head import FrozenViewHead,FrozenLinearHead,metric_label_weights
from src.config import TARGET_COLUMNS
from src.metrics import optimize_quality_blend
from src.quality_ranking import quality_ranking_loss
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from scripts.experiment_paths import model_path


@torch.inference_mode()
def predict(model,loader,device):
    model.eval();result=[]
    for images,geometry,*_ in loader:
        result.append(model(images.to(device),geometry.to(device)).sigmoid().cpu().numpy())
    return np.concatenate(result)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='data/dinov2_b336')
    ap.add_argument('--data',default='data/AIC_data');ap.add_argument('--output',default='experiments/dino/models/models_dinov2_stat')
    ap.add_argument('--fold',type=int,default=0);ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--loss',choices=['bce','metric'],default='metric')
    ap.add_argument('--quality-rank-weight',type=float,default=0.)
    ap.add_argument('--head-type',choices=['attention','linear'],default='attention')
    ap.add_argument('--no-geometry-layernorm',action='store_true')
    ap.add_argument('--include-local',action='store_true',help='Add local surface features to the selected statistical set')
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--device',default='cuda')
    args=ap.parse_args();cache=Path(args.cache);root=Path(args.data);out=model_path(args.output)
    if args.no_geometry_layernorm and args.head_type!='attention':
        raise ValueError('Geometry LayerNorm ablation requires attention head')
    if out.exists():raise FileExistsError('Fresh output required')
    from src.pretrained_policy import require_open_weights
    require_open_weights(json.loads((cache/'config.json').read_text())['backbone'])
    metadata=json.loads((cache/'train_complete.json').read_text())
    labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id')
    ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
    if not ids.is_unique or set(ids)!=set(labels.index) or metadata['rows']!=len(ids):
        raise ValueError('Cache must cover exactly all training IDs; smoke cache is not training data')
    images=np.load(cache/'train.npy',mmap_mode='r')
    if list(images.shape)!=metadata['shape'] or not np.isfinite(images).all():raise ValueError('Invalid feature cache')
    images=np.array(images,dtype=np.float32)
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
    folds=pd.read_csv(model_path('models/folds.csv'),dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
    tr=np.flatnonzero(folds!=args.fold);va=np.flatnonzero(folds==args.fold)
    frame,groups,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids]
    selected=json.loads(model_path('models_stat_v1/selection.json').read_text())['columns']
    if args.include_local:selected=list(dict.fromkeys(selected+groups['local']))
    cleaner=FeatureCleaner().fit(frame.iloc[tr][selected]);frame=cleaner.transform(frame)
    median=frame.iloc[tr].median().fillna(0);geometry=frame.fillna(median).to_numpy(np.float32)
    mean=geometry[tr].mean(0);std=geometry[tr].std(0).clip(1e-6)
    geometry=np.clip((geometry-mean)/std,-10,10)
    out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(vars(args),indent=2))
    torch.manual_seed(args.seed);np.random.seed(args.seed);torch.set_num_threads(4)
    device=torch.device(args.device)
    head=FrozenLinearHead if args.head_type=='linear' else FrozenViewHead
    model=head(images.shape[-1],len(cleaner.columns)).to(device)
    if args.no_geometry_layernorm:model.geometry[0]=torch.nn.Identity()
    def loader(indices,shuffle):
        ds=TensorDataset(torch.from_numpy(images[indices]),torch.from_numpy(geometry[indices]),torch.from_numpy(y[indices]))
        return DataLoader(ds,batch_size=64,shuffle=shuffle,generator=torch.Generator().manual_seed(args.seed))
    train=loader(tr,True);valid=loader(va,False)
    target=torch.from_numpy(y[tr]);positive=target.sum(0)
    pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6).to(device)
    weights=metric_label_weights(target).to(device) if args.loss=='metric' else torch.ones(11,device=device)/11
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw,reduction='none')
    history=[];best=-1.
    for epoch in range(args.epochs):
        model.train();running=0.
        for x,g,t in train:
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device),g.to(device));target_batch=t.to(device)
            loss=(criterion(logits,target_batch)*weights).sum(1).mean()
            if args.quality_rank_weight:
                loss=loss+args.quality_rank_weight*quality_ranking_loss(logits[:,-1],target_batch[:,-1])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();running+=loss.item()
        scheduler.step();p=predict(model,valid,device)
        a,r,t,metrics=optimize_quality_blend(y[va],p)
        record={'epoch':epoch+1,'loss':running/len(train),'metrics':metrics}
        history.append(record);(out/'history.json').write_text(json.dumps(history,indent=2));print(record,flush=True)
        if metrics['score']>best:
            best=metrics['score']
            torch.save({'model':model.state_dict(),'image_dim':images.shape[-1],'geometry_dim':len(cleaner.columns),
                'stat_columns':cleaner.columns,'stat_median':median.to_numpy(),'stat_mean':mean,'stat_std':std,
                'fold':args.fold,'seed':args.seed,'cache':str(cache),'head_type':args.head_type,
                'no_geometry_layernorm':args.no_geometry_layernorm,'quality_alpha':a,'quality_rule':r,
                'thresholds':t,'metrics':metrics,'note':'Frozen DINOv2 + a single learned head; validation-selected checkpoint.'},out/f'fold_{args.fold}.pt')
            pd.DataFrame(p,index=ids.iloc[va].to_numpy(),columns=['p_'+c for c in TARGET_COLUMNS]).rename_axis('item_id').to_csv(out/f'oof_image_fold_{args.fold}.csv')
    print('FINISHED',out,flush=True)


if __name__=='__main__':main()
