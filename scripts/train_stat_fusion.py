"""Single ConvNeXt + feature-fusion model, same-fold warm start, no prediction blending."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from src.config import TARGET_COLUMNS
from src.model import MultiViewNet
from src.data import MultiViewDataset
from src.paths import build_file_index,resolve_split_dir
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend
from scripts.train import seed_everything,loader,infer
from scripts.experiment_paths import model_default, model_path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--output',default=model_default('models_base_stat_fusion'));ap.add_argument('--fold',type=int,default=0)
    ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--accumulation',type=int,default=8)
    ap.add_argument('--smoke-steps',type=int,default=0)
    ap.add_argument('--no-stat-branch',action='store_true',help='Matched training control: original Base without the statistical residual')
    args=ap.parse_args();root=Path(args.data);out=model_path(args.output)
    if out.exists():raise FileExistsError('Use a fresh output directory; never overwrite an experiment')
    out.mkdir(parents=True);seed_everything(42+args.fold)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    checkpoint=model_path('models_runB')/f'fold_{args.fold}.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved['fold']!=args.fold:raise ValueError('Checkpoint/split mismatch')
    frame=pd.read_csv(root/'train.csv',dtype={'item_id':str})
    folds=pd.read_csv(model_path('models_runB/folds.csv'),dtype={'item_id':str}).set_index('item_id').loc[frame.item_id,'fold'].to_numpy()
    tr=np.flatnonzero(folds!=args.fold);va=np.flatnonzero(folds==args.fold)
    features=pd.read_csv(root/'train_features.csv',dtype={'item_id':str})
    images=build_file_index(resolve_split_dir(root,'train'),'.png')
    # No reflection: historical augmentation inverted white background to cyan.
    train=MultiViewDataset(frame.iloc[tr],images,features,saved['image_size'],train=False)
    valid=MultiViewDataset(frame.iloc[va],images,features,saved['image_size'],train=False)
    if train.feature_names!=saved['feature_names']:raise ValueError('Original feature schema mismatch')
    for ds in [train,valid]:ds.geometry=(ds.geometry-saved['geometry_mean'])/saved['geometry_std']
    stat,_,_=assemble(root,'train');stat=cleaned_geometry(stat).loc[frame.item_id]
    selected=json.loads(model_path('models_stat_v1/selection.json').read_text())['columns']
    cleaner=FeatureCleaner().fit(stat.iloc[tr][selected])
    raw=cleaner.transform(stat);median=raw.iloc[tr].median().fillna(0)
    values=raw.fillna(median).to_numpy(np.float32)
    mean=values[tr].mean(0);std=values[tr].std(0).clip(1e-6)
    values=np.clip((values-mean)/std,-10,10)
    train.geometry=np.concatenate([train.geometry,values[tr]],1)
    valid.geometry=np.concatenate([valid.geometry,values[va]],1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    stat_dim=0 if args.no_stat_branch else len(cleaner.columns)
    model=MultiViewNet(len(saved['feature_names']),len(TARGET_COLUMNS),saved['backbone'],
                       pretrained=False,stat_dim=stat_dim)
    missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    if unexpected or any(not n.startswith('stat_encoder.') for n in missing):raise ValueError((missing,unexpected))
    model=model.to(device,memory_format=torch.channels_last)
    train_loader=loader(train,args.batch_size,args.workers,True,42+args.fold)
    valid_loader=loader(valid,args.batch_size,args.workers,False)
    # Keep loss identical to the old neural recipe to isolate feature fusion first.
    y=frame[TARGET_COLUMNS].to_numpy(np.int8);positive=y[tr].sum(0)
    pos_weight=torch.tensor(np.sqrt((len(tr)-positive)/np.maximum(positive,1)),device=device,dtype=torch.float32).clamp(.75,6)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    history=[];best=-1.
    for epoch in range(args.epochs):
        # Warm-up only tabular/head parameters; then fine-tune the final backbone stage.
        for name,p in model.named_parameters():
            p.requires_grad_(not name.startswith('backbone.') or (epoch>0 and name.startswith('backbone.stages.3.')))
        optimizer=torch.optim.AdamW([
            {'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')],'lr':2e-6},
            {'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')],'lr':1e-4 if epoch==0 else 3e-5}],weight_decay=2e-4)
        model.train();model.backbone.eval() # frozen stages stay deterministic; ConvNeXt has no BN adaptation.
        optimizer.zero_grad(set_to_none=True);running=0.;started=time.time()
        steps=min(len(train_loader),args.smoke_steps) if args.smoke_steps else len(train_loader)
        for step,batch in enumerate(train_loader):
            if step>=steps:break
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                logits=model(batch['images'].to(device),batch['geometry'].to(device))
                loss=criterion(logits,batch['target'].to(device))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            window=min(args.accumulation,steps-(step//args.accumulation)*args.accumulation)
            scaler.scale(loss/window).backward();running+=loss.item()
            if (step+1)%args.accumulation==0 or step+1==steps:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            if (step+1)%100==0 or step+1==steps:
                print(f'epoch={epoch+1} step={step+1}/{steps} loss={running/(step+1):.5f} seconds={time.time()-started:.1f}',flush=True)
        if args.smoke_steps:
            print('SMOKE_OK',torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,flush=True);continue
        p=infer(model,valid_loader,device,tta=False)
        a,r,t,metrics=optimize_quality_blend(y[va],p)
        record={'epoch':epoch+1,'metrics':metrics,'calibration_on_validation':True,'tta':False}
        history.append(record);(out/'history.json').write_text(json.dumps(history,indent=2))
        print('VALID',record,flush=True)
        if metrics['score']>best:
            best=metrics['score']
            torch.save({'model':model.state_dict(),'backbone':saved['backbone'],'image_size':saved['image_size'],
                'feature_names':saved['feature_names'],'geometry_mean':saved['geometry_mean'],'geometry_std':saved['geometry_std'],
                'stat_columns':cleaner.columns,'stat_median':median.to_numpy(),'stat_mean':mean,'stat_std':std,
                'stat_dim':stat_dim,'fold':args.fold,'seed':42+args.fold,'columns':TARGET_COLUMNS,
                'source_checkpoint':str(checkpoint),'val_metrics':metrics,'quality_alpha':a,'quality_rule':r,
                'thresholds':t},out/f'fold_{args.fold}.pt')
            pd.DataFrame(p,index=frame.iloc[va].item_id,columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/f'oof_image_fold_{args.fold}.csv')
    print('FINISHED',out,flush=True)


if __name__=='__main__':main()
