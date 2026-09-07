"""Fold-local supervised DGCNN baseline on deterministic area-sampled meshes."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.dgcnn_encoder import DGCNNMultilabel
from src.metrics import optimize_quality_blend
from src.paths import build_file_index,resolve_split_dir
from src.openshape_features import prepare_openshape_points
from scripts.train import seed_everything


class MeshPoints(Dataset):
    def __init__(self,frame,index,points,seed):
        self.frame=frame.reset_index(drop=True);self.index=index;self.points=points;self.seed=seed
        self.y=self.frame[TARGET_COLUMNS].to_numpy(np.float32)
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        item=self.frame.item_id.iloc[i]
        with np.load(self.index[item],allow_pickle=False) as mesh:
            # XYZ is a prefix of the reviewed area-uniform point preparation.
            x=prepare_openshape_points(mesh['vertices'],mesh['faces'],self.points,self.seed+i)[:3]
        return torch.from_numpy(x),torch.from_numpy(self.y[i]),item


def predict(model,loader,device):
    rows=[]
    model.eval()
    with torch.inference_mode():
        for x,_,_ in loader: rows.append(model(x.to(device,non_blocking=True)).sigmoid().cpu().numpy())
    return np.concatenate(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data/AIC_data');ap.add_argument('--output',required=True)
    ap.add_argument('--fold',type=int,default=0);ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--points',type=int,default=1024);ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    if args.points<64 or args.batch_size<1:raise ValueError('Invalid point or batch count')
    seed_everything(args.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root=Path(args.data);frame=pd.read_csv(root/'train.csv',dtype={'item_id':str})
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[frame.item_id,'fold'].to_numpy()
    train=frame.loc[folds!=args.fold];valid=frame.loc[folds==args.fold]
    index=build_file_index(resolve_split_dir(root,'train'),'.npz')
    train_loader=DataLoader(MeshPoints(train,index,args.points,args.seed),batch_size=args.batch_size,shuffle=True,
        num_workers=args.workers,pin_memory=device.type=='cuda',persistent_workers=args.workers>0)
    valid_loader=DataLoader(MeshPoints(valid,index,args.points,args.seed),batch_size=args.batch_size,shuffle=False,
        num_workers=args.workers,pin_memory=device.type=='cuda',persistent_workers=args.workers>0)
    model=DGCNNMultilabel().to(device)
    # Transfer all compatible DGCNN layers; classifier is deliberately fresh.
    state=torch.load('data/pretrained/dgcnn/model.cls.1024.t7',map_location='cpu',weights_only=True)
    model.encoder.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    positive=train[TARGET_COLUMNS].sum().to_numpy(np.float32)
    pos_weight=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1)).clip(.75,6)).to(device)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');best=-1.;history=[]
    out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(vars(args),indent=2))
    for epoch in range(args.epochs):
        model.train();running=0.;started=time.monotonic()
        for step,(x,y,_) in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                loss=criterion(model(x.to(device,non_blocking=True)),y.to(device,non_blocking=True))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();running+=loss.item()
            if step%100==0:print('TRAIN',epoch+1,step,round(running/step,5),round(time.monotonic()-started,1),flush=True)
        p=predict(model,valid_loader,device);y=valid[TARGET_COLUMNS].to_numpy(np.float32)
        alpha,rule,thresholds,metrics=optimize_quality_blend(y,p)
        record={'epoch':epoch+1,'loss':running/max(step,1),'metrics':metrics};history.append(record)
        (out/'history.json').write_text(json.dumps(history,indent=2));print('VALID',record,flush=True)
        if metrics['score']>best:
            best=metrics['score'];torch.save({'model':model.state_dict(),'metrics':metrics,'thresholds':thresholds,
                'quality_alpha':alpha,'quality_rule':rule,'fold':args.fold,'config':vars(args)},out/f'fold_{args.fold}.pt')
            pd.DataFrame(p,index=valid.item_id,columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/f'oof_fold_{args.fold}.csv')
    print('FINISHED',out,flush=True)


if __name__=='__main__':main()
