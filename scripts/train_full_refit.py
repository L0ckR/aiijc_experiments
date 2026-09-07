"""Full 8964-row refit of the validated frozen-head -> last-four-block recipe.

No validation rows are used for checkpoint selection here; epoch counts and
schedule horizons are frozen from earlier fold experiments.
"""
import argparse,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from torchvision.transforms import v2,InterpolationMode
from src.config import TARGET_COLUMNS
from src.data import MultiViewDataset,IMAGENET_MEAN,IMAGENET_STD
from src.frozen_view_head import FrozenViewHead
from src.dino_stat_net import DinoStatNet
from src.pretrained_policy import require_open_weights
from src.paths import build_file_index


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.')
    ap.add_argument('--smoke-steps',type=int,default=0)
    ap.add_argument('--image-root',help='Optional local recursive PNG root for smoke/reproduction')
    ap.add_argument('--output',help='Optional fresh result directory')
    args=ap.parse_args();root=Path(args.root);cfg=json.loads((root/'config.json').read_text())
    require_open_weights(cfg['backbone'])
    if not torch.cuda.is_available():raise RuntimeError('GPU required for this refit')
    out=Path(args.output) if args.output else root/('smoke' if args.smoke_steps else 'result')
    if out.exists():raise FileExistsError('Fresh result directory required')
    out.mkdir()
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda');started=time.monotonic()
    with np.load(root/'training.npz',allow_pickle=False) as data:
        x=data['images'];g=data['geometry'];y=data['labels'];ids=data['ids']
        testg=data['test_geometry'];testids=data['test_ids']
    if len(ids)!=8964 or len(set(ids))!=8964 or len(testids)!=669:raise ValueError('Full-refit coverage required')
    if not all(np.isfinite(a).all() for a in [x,g,y,testg]):raise ValueError('Nonfinite data')
    head=FrozenViewHead(x.shape[-1],g.shape[-1]).to(device)
    positive=y.sum(0)
    pw=torch.tensor(np.sqrt((len(y)-positive)/np.maximum(positive,1)),device=device).clamp(.75,6)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['head_schedule_epochs'])
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(g),torch.from_numpy(y)),
        batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
    for epoch in range(1 if args.smoke_steps else cfg['head_epochs']):
        head.train();total=0.
        for step,(views,geometry,target) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(head(views.to(device).float(),geometry.to(device)),target.to(device))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite head loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);optimizer.step();total+=loss.item()
            if args.smoke_steps and step+1>=args.smoke_steps:break
        scheduler.step();print('HEAD',epoch+1,'loss',total/(step+1),flush=True)
    torch.save({'model':head.state_dict(),'config':cfg,'rows':len(ids)},out/'head.pt')
    del loader,x,optimizer,scheduler
    # Original fine-tuner was a separate seeded process after head training.
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=DinoStatNet(g.shape[1],image_size=cfg['size'],backbone=cfg['backbone'],unfreeze_blocks=4).to(device)
    model.head.load_state_dict(head.state_dict());del head
    columns=cfg['stat_columns']
    geometry=pd.DataFrame(g,columns=columns);geometry.insert(0,'item_id',ids)
    frame=pd.DataFrame(y,columns=TARGET_COLUMNS);frame.insert(0,'item_id',ids)
    index={str(i):root/'images'/f'{i}.png' for i in np.r_[ids,testids]}
    if args.image_root:
        available=build_file_index(Path(args.image_root),'.png')
        index={str(i):available[str(i)] for i in np.r_[ids,testids]}
    elif not (root/'images_complete.json').exists():raise ValueError('Require verified PNG download marker')
    if not all(p.exists() for p in index.values()):raise ValueError('Missing images; finish checksum-verified download first')
    transform=v2.Compose([v2.ToImage(),v2.Resize((cfg['size'],cfg['size']),interpolation=InterpolationMode.BICUBIC,antialias=True),
        v2.ToDtype(torch.float32,scale=True),v2.Normalize(cfg.get('mean',IMAGENET_MEAN),cfg.get('std',IMAGENET_STD))])
    dataset=MultiViewDataset(frame,index,geometry,cfg['size'],False);dataset.transform=transform
    loader=DataLoader(dataset,batch_size=1,shuffle=True,num_workers=2,pin_memory=True,persistent_workers=True,
        generator=torch.Generator().manual_seed(42))
    optimizer=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},
        {'params':model.head.parameters(),'lr':5e-5}],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['fine_schedule_epochs'])
    scaler=torch.amp.GradScaler('cuda');history=[]
    for epoch in range(1 if args.smoke_steps else cfg['fine_epochs']):
        tracked=next(p for p in model.backbone.parameters() if p.requires_grad)
        before=tracked.detach().clone() if args.smoke_steps else None
        model.train();model.backbone.eval();optimizer.zero_grad(set_to_none=True);total=0.
        steps=min(args.smoke_steps,len(loader)) if args.smoke_steps else len(loader)
        for step,batch in enumerate(loader):
            if step>=steps:break
            loss=criterion(model(batch['images'].to(device),batch['geometry'].to(device)),batch['target'].to(device))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fine-tune loss')
            window=min(8,steps-(step//8)*8);scaler.scale(loss/window).backward();total+=loss.item()
            if (step+1)%8==0 or step+1==steps:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            if (step+1)%100==0 or step+1==steps:print('FINE',epoch+1,step+1,steps,total/(step+1),flush=True)
        scheduler.step();history.append({'epoch':epoch+1,'loss':total/steps,'steps':steps})
        if args.smoke_steps and torch.equal(before,tracked.detach()):raise RuntimeError('Smoke requires actual backbone update')
        torch.save({'model':model.state_dict(),'config':cfg,'history':history,'train_ids':ids.tolist(),
            'smoke_only':bool(args.smoke_steps),'full_refit':not bool(args.smoke_steps)},out/'model.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
    if args.smoke_steps:print('SMOKE_COMPLETE',flush=True);return
    testgeometry=pd.DataFrame(testg,columns=columns);testgeometry.insert(0,'item_id',testids)
    testset=MultiViewDataset(pd.DataFrame({'item_id':testids}),index,testgeometry,cfg['size'],False);testset.transform=transform
    testloader=DataLoader(testset,batch_size=1,num_workers=2,pin_memory=True)
    model.eval();pred=[]
    with torch.inference_mode():
        for batch in testloader:
            pred.append(model(batch['images'].to(device),batch['geometry'].to(device)).sigmoid().cpu().numpy())
    p=np.concatenate(pred)
    if p.shape!=(669,11) or not np.isfinite(p).all():raise ValueError('Invalid test probabilities')
    pd.DataFrame(p,index=pd.Index(testids,name='item_id'),columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/'probabilities.csv')
    (out/'complete.json').write_text(json.dumps({'full_refit':True,'rows':8964,'test_rows':669,
        'seconds':time.monotonic()-started,'device':torch.cuda.get_device_name(0),'config':cfg}))
    print('FULL_REFIT_COMPLETE',cfg['variant'],flush=True)


if __name__=='__main__':main()
