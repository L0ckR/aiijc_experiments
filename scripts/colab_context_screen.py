"""Independent T4 experiment: cross-view context, not model ensembling."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset,DataLoader
from src.frozen_view_head import FrozenViewHead,FrozenOrderedHead,FrozenSeparateTasks,soft_f1_loss,metric_label_weights,mixup_features,asymmetric_loss
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',choices=['context','f1','mixup','geonorm','asl','width','ordered','slowlong','qualityweight','separate','smoothing'],default='context')
    args=parser.parse_args()
    data=np.load('/content/mesh_context/screen.npz');x=data['x'].astype(np.float32);g=data['g'];y=data['y']
    n,c=int(data['n']),int(data['c']);device=torch.device('cuda');torch.set_num_threads(2)
    out=Path('/content/mesh_context')/(args.experiment+'_results.json');records=[]
    for seed in [42,43]:
        for variant in [0,1]:
            blocks=variant if args.experiment=='context' else 0
            f1_weight=.5*variant if args.experiment=='f1' else 0.
            mix_alpha=.2*variant if args.experiment=='mixup' else 0.
            mix_rng=np.random.default_rng(seed);mix_generator=torch.Generator().manual_seed(seed)
            started=time.monotonic();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            width=512 if args.experiment=='width' and variant==1 else 256
            if args.experiment=='separate' and variant==1:
                model=FrozenSeparateTasks(x.shape[-1],g.shape[-1]).to(device)
            elif args.experiment=='ordered' and variant==1:
                model=FrozenOrderedHead(x.shape[-1],g.shape[-1]).to(device)
            else:model=FrozenViewHead(x.shape[-1],g.shape[-1],context_blocks=blocks,width=width).to(device)
            no_geometry_layernorm=args.experiment=='geonorm' and variant==1
            if no_geometry_layernorm:model.geometry[0]=torch.nn.Identity()
            train=DataLoader(TensorDataset(torch.from_numpy(x[:n]),torch.from_numpy(g[:n]),torch.from_numpy(y[:n])),
                batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
            positives=y[:n].sum(0);pw=torch.tensor(np.sqrt((n-positives)/np.maximum(positives,1)),device=device).clamp(.75,6)
            criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
            if args.experiment=='asl' and variant==1:criterion=asymmetric_loss
            label_weights=metric_label_weights(torch.from_numpy(y[:n])).to(device)
            if args.experiment=='qualityweight' and variant==1:
                elementwise=torch.nn.BCEWithLogitsLoss(pos_weight=pw,reduction='none')
                criterion=lambda logits,target:(elementwise(logits,target)*label_weights).sum(1).mean()
            epochs=40 if args.experiment=='slowlong' and variant==1 else 8
            learning_rate=1e-4 if args.experiment=='slowlong' and variant==1 else 5e-4
            opt=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.01)
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
            for epoch in range(epochs):
                model.train()
                for a,b,t in train:
                    if mix_alpha:
                        a,b,t=mixup_features(a,b,t,float(mix_rng.beta(mix_alpha,mix_alpha)),torch.randperm(len(t),generator=mix_generator))
                    opt.zero_grad(set_to_none=True);target=t.to(device);logits=model(a.to(device),b.to(device))
                    if args.experiment=='smoothing' and variant==1:target=.95*target+.025
                    loss=criterion(logits,target)
                    if f1_weight:loss=loss+f1_weight*soft_f1_loss(logits,target,label_weights)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
                schedule.step()
            model.eval();prob=[]
            with torch.inference_mode():
                for i in range(n,len(y),64):prob.append(model(torch.from_numpy(x[i:i+64]).to(device),torch.from_numpy(g[i:i+64]).to(device)).sigmoid().cpu().numpy())
            prob=np.concatenate(prob);a,r,t,_=optimize_quality_blend(y[n:n+c],prob[:c])
            metrics=competition_score(y[n+c:],enforce_quality_consistency(prob[c:],a,r)>=t)
            record={'seed':seed,'variant':variant,'experiment':args.experiment,'epochs':epochs,'learning_rate':learning_rate,'width':width,'context_blocks':blocks,'f1_weight':f1_weight,'mixup_alpha':mix_alpha,'no_geometry_layernorm':no_geometry_layernorm,'metrics':metrics,'seconds':time.monotonic()-started}
            records.append(record);out.write_text(json.dumps(records,indent=2));print(record,flush=True)
    print('FINISHED',flush=True)

if __name__=='__main__':main()
