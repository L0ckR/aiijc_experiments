"""One-epoch fold-local MeshNet gate; no pretrained weights or mesh repair."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.mesh_face_features import prepare_meshnet_faces
from src.metrics import optimize_quality_blend
from src.paths import build_file_index,resolve_split_dir
from scripts.train import seed_everything


class FaceMeshes(Dataset):
    def __init__(self,frame,index,count,seed):
        self.frame=frame.reset_index(drop=True);self.index=index;self.count=count;self.seed=seed
        self.y=self.frame[TARGET_COLUMNS].to_numpy(np.float32)
    def __len__(self):return len(self.frame)
    def __getitem__(self,i):
        item=self.frame.item_id.iloc[i]
        with np.load(self.index[item],allow_pickle=False) as mesh:
            x=prepare_meshnet_faces(mesh['vertices'],mesh['faces'],self.count,self.seed+i)
        return tuple(torch.from_numpy(a) for a in x),torch.from_numpy(self.y[i]),item


def logits(model,loader,device):
    rows=[];model.eval()
    with torch.inference_mode():
        for parts,_,_ in loader: rows.append(model(*(x.to(device,non_blocking=True) for x in parts)).sigmoid().cpu().numpy())
    return np.concatenate(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--meshnet-root',required=True)
    ap.add_argument('--data',default='data/AIC_data');ap.add_argument('--fold',type=int,default=0);ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--faces',type=int,default=256);ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--lr',type=float,default=6e-4);ap.add_argument('--seed',type=int,default=42);args=ap.parse_args()
    out=Path(args.output);root=Path(args.data);meshnet=Path(args.meshnet_root)
    if out.exists():raise FileExistsError('Fresh output required')
    if not (meshnet/'models/MeshNet.py').is_file():raise FileNotFoundError('Expected reviewed MeshNet source tree')
    sys.path.insert(0,str(meshnet));from models.MeshNet import MeshNet
    seed_everything(args.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frame=pd.read_csv(root/'train.csv',dtype={'item_id':str});folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[frame.item_id,'fold'].to_numpy()
    train=frame.loc[folds!=args.fold];valid=frame.loc[folds==args.fold];index=build_file_index(resolve_split_dir(root,'train'),'.npz')
    make=lambda x:DataLoader(FaceMeshes(x,index,args.faces,args.seed),batch_size=args.batch_size,shuffle=x is train,num_workers=args.workers,
        pin_memory=device.type=='cuda',persistent_workers=args.workers>0)
    tl,vl=make(train),make(valid)
    cfg={'structural_descriptor':{'num_kernel':64,'sigma':.2},'mesh_convolution':{'aggregation_method':'Concat'},
         'mask_ratio':0.,'dropout':.3,'num_classes':11}
    model=MeshNet(cfg).to(device);positive=train[TARGET_COLUMNS].sum().to_numpy(np.float32)
    pw=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1)).clip(.75,6)).to(device)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=pw);opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=5e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');out.mkdir();history=[];best=-1.
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    for epoch in range(args.epochs):
        model.train();running=0.;started=time.monotonic()
        for step,(parts,y,_) in enumerate(tl,1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',enabled=device.type=='cuda'):
                loss=loss_fn(model(*(x.to(device,non_blocking=True) for x in parts)),y.to(device,non_blocking=True))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();running+=loss.item()
            if step%100==0:print('TRAIN',epoch+1,step,round(running/step,5),round(time.monotonic()-started,1),flush=True)
        p=logits(model,vl,device);alpha,rule,t,metrics=optimize_quality_blend(valid[TARGET_COLUMNS].to_numpy(np.float32),p)
        rec={'epoch':epoch+1,'loss':running/max(step,1),'metrics':metrics};history.append(rec);print('VALID',rec,flush=True)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if metrics['score']>best:
            best=metrics['score'];torch.save({'model':model.state_dict(),'metrics':metrics,'thresholds':t,'quality_alpha':alpha,'quality_rule':rule},out/f'fold_{args.fold}.pt')
    print('FINISHED',out,flush=True)


if __name__=='__main__':main()
