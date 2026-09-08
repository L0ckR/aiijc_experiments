"""Same-fold DINOv2 image fine-tuning from the best frozen-head checkpoint."""
import argparse,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2,InterpolationMode
from src.dino_stat_net_v2 import DinoStatNetV2 as DinoStatNet
from src.foreground_crop import ForegroundCrop
from src.data_v2 import MultiViewDatasetStrict as MultiViewDataset
from src.data import IMAGENET_MEAN,IMAGENET_STD
from src.paths import resolve_split_dir
from src.paths_v2 import build_file_index_strict as build_file_index
from src.training_contracts import microbatch_sizes, accumulation_weight, OptimizerUpdateAudit
from src.precision_contract import training_precision_contract, apply_precision_contract

from src.tabular_pipeline import assemble,cleaned_geometry
from src.config import TARGET_COLUMNS
from src.calibration_workflow_v2 import optimize_quality_blend_exact as optimize_quality_blend
from scripts.train_v2 import loader,infer,seed_everything
from scripts.experiment_paths import model_default, model_path


def cache_transform(config, normal_flip=False):
    from src.normal_shading import NormalShading
    from src.normal_reflection import RandomForegroundNormalFlip
    if normal_flip and config.get('normal_shading',False):
        raise ValueError('Normal reflection experiment requires raw normal maps')
    size=int(config['size'])
    return v2.Compose(([NormalShading()] if config.get('normal_shading',False) else [])+
        ([ForegroundCrop()] if config.get('foreground_crop',False) else [])+
        [v2.ToImage()]+([RandomForegroundNormalFlip()] if normal_flip else [])+
        [v2.Resize((size,size),interpolation=InterpolationMode.BICUBIC,antialias=True),
         v2.ToDtype(torch.float32,scale=True),
         v2.Normalize(config.get('mean',IMAGENET_MEAN),config.get('std',IMAGENET_STD))])


def execution_epochs(scheduler_epochs,stop_after_epochs=None):
    if scheduler_epochs<1:raise ValueError('Positive scheduler horizon required')
    if stop_after_epochs is not None and not 1<=stop_after_epochs<=scheduler_epochs:
        raise ValueError('Execution budget must be in [1,scheduler horizon]')
    return scheduler_epochs if stop_after_epochs is None else stop_after_epochs


def require_fresh_output(path):
    path=Path(path)
    if path.exists():raise FileExistsError('Use a fresh output directory; existing checkpoints/config cannot be overwritten')


def final_epoch_metadata(saved_seed,normal_flip,declared_epochs,executed_epochs):
    return dict(seed=int(saved_seed),actual_training_seed=int(saved_seed),
        train_normal_flip_mode=('foreground' if normal_flip else 'none'),
        normal_flip_mode=('foreground' if normal_flip else 'none'),
        oof_tta_mode='none',image_tta_mode='none',threshold_optimizer='float64_v2',
        checkpoint_selection='fixed_declared_final_epoch',declared_epochs=int(declared_epochs),
        executed_epochs=int(executed_epochs),prediction_role='development_fold_requires_source_head_lineage',
        metrics_kind='same_fold_tuned_calibration',source_head_lineage_validated=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--head',default=model_default('models_dinov2_stat_bce/fold_0.pt'))
    ap.add_argument('--backbone',default='vit_base_patch14_dinov2.lvd142m',
        choices=['vit_base_patch14_dinov2.lvd142m','vit_so400m_patch16_siglip_384.v2_webli',
                 'vit_large_patch16_dinov3.lvd1689m','vit_large_patch14_reg4_dinov2.lvd142m',
                 'vit_large_patch14_dinov2.lvd142m','vit_large_patch14_clip_224.openai'])
    ap.add_argument('--output',default='experiments/dino/models/20260908_finetune_v2_r01');ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--unfreeze-blocks',type=int,default=4);ap.add_argument('--smoke-steps',type=int,default=0)
    ap.add_argument('--gradient-checkpointing',action='store_true')
    ap.add_argument('--unfreeze-pool',action='store_true',help='Opt-in supervised adaptation of the existing pretrained attention pool')
    ap.add_argument('--stop-after-epochs',type=int,help='Bound executed epochs while retaining --epochs scheduler horizon')
    ap.add_argument('--gpu-memory-gib',type=float,help='Optional per-process CUDA allocator cap')
    ap.add_argument('--normal-flip',action='store_true',
        help='Train-only foreground normal reflection; preserve white background')
    ap.add_argument('--loss',choices=['bce','metric'],default='bce')
    ap.add_argument('--near-good-weight',type=float,default=1.,help='Quality-only weight for good and single-defect training objects')
    ap.add_argument('--quality-sample-weights',help='CSV of item_id,quality_loss_weight with exact training-only coverage')
    ap.add_argument('--grad-scale',type=float,default=65536.)
    ap.add_argument('--batch-size',type=int,default=1);ap.add_argument('--accumulation',type=int,default=8)
    ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    if args.batch_size<1 or args.accumulation<1 or args.smoke_steps<0 or args.workers<0:
        raise ValueError('batch-size/accumulation must be positive; smoke-steps/workers must be nonnegative')
    epochs_to_run=execution_epochs(args.epochs,args.stop_after_epochs)
    if not math.isfinite(args.near_good_weight) or args.near_good_weight < 1:
        raise ValueError('near-good weight must be finite and >=1')
    if args.quality_sample_weights and args.near_good_weight != 1:
        raise ValueError('Use either external quality weights or near-good weights, not both')
    if args.gpu_memory_gib is not None and (not math.isfinite(args.gpu_memory_gib) or args.gpu_memory_gib<=0):raise ValueError('GPU allocator cap must be finite and positive')
    from src.pretrained_policy import require_open_weights,PINNED_REVISIONS
    require_open_weights(args.backbone)
    root=Path(args.data);out=model_path(args.output);args.head=str(model_path(args.head))
    require_fresh_output(out)
    saved=torch.load(args.head,map_location='cpu',weights_only=False);fold=saved['fold'];seed_everything(saved['seed'])
    if saved.get('head_type','attention')!='attention':raise ValueError('This fine-tuner requires the attention head')
    cache_config=json.loads((Path(saved['cache'])/'config.json').read_text())
    if cache_config.get('last_blocks',1)!=1:raise ValueError('Multi-layer cache requires a matching multi-layer fine-tuner')
    if cache_config.get('patch_pooling','mean')!='mean':raise ValueError('Non-mean pooling requires a matching fine-tuner')
    if cache_config['backbone']!=args.backbone:
        raise ValueError('Explicit backbone must match the source head feature cache')
    revision=PINNED_REVISIONS.get(args.backbone)
    if revision and cache_config.get('weight_revision')!=revision:
        raise ValueError('Fine-tuning weights must match the cached encoder revision')
    image_size=int(cache_config['size'])
    out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(dict(vars(args),training_contract_version=2,precision_contract=training_precision_contract()),indent=2))
    frame=pd.read_csv(root/'train.csv',dtype={'item_id':str})
    folds=pd.read_csv(model_path('models/folds.csv'),dtype={'item_id':str}).set_index('item_id').loc[frame.item_id,'fold'].to_numpy()
    tr=np.flatnonzero(folds!=fold);va=np.flatnonzero(folds==fold)
    quality_weight_lookup=None
    quality_weight_provenance=None
    if args.quality_sample_weights:
        from src.quality_sample_weights import load_quality_loss_weights
        quality_weight_lookup,quality_weight_provenance=load_quality_loss_weights(args.quality_sample_weights,frame.iloc[tr].item_id)
        (out/'quality_sample_weights.json').write_text(json.dumps(quality_weight_provenance,indent=2)+'\n')
    stat,_,_=assemble(root,'train');stat=cleaned_geometry(stat).loc[frame.item_id,saved['stat_columns']]
    values=stat.replace([np.inf,-np.inf],np.nan).to_numpy(np.float32)
    values=np.where(np.isnan(values),saved['stat_median'],values).astype(np.float32)
    values=np.clip((values-saved['stat_mean'])/saved['stat_std'],-10,10)
    geometry=pd.DataFrame(values,columns=saved['stat_columns']);geometry.insert(0,'item_id',frame.item_id.to_numpy())
    index=build_file_index(resolve_split_dir(root,'train'),'.png')
    datasets=[]
    for is_train,idx in [(True,tr),(False,va)]:
        ds=MultiViewDataset(frame.iloc[idx],index,geometry,image_size,False)
        ds.transform=cache_transform(cache_config,normal_flip=args.normal_flip and is_train)
        datasets.append(ds)
    train=loader(datasets[0],args.batch_size,args.workers,True,saved['seed'])
    valid=loader(datasets[1],args.batch_size,args.workers,False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.gpu_memory_gib is not None and device.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=DinoStatNet(saved['geometry_dim'],image_size=image_size,
        unfreeze_blocks=args.unfreeze_blocks,backbone=args.backbone,unfreeze_pool=args.unfreeze_pool).to(device)
    if args.gradient_checkpointing:model.backbone.set_grad_checkpointing(True)
    if saved.get('no_geometry_layernorm',False):model.head.geometry[0]=torch.nn.Identity()
    model.head.load_state_dict(saved['model'])
    optimizer=torch.optim.AdamW([
        {'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':1e-5},
        {'params':model.head.parameters(),'lr':5e-5}],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    y=frame[TARGET_COLUMNS].to_numpy(np.float32);positives=y[tr].sum(0)
    pw=torch.tensor(np.sqrt((len(tr)-positives)/np.maximum(positives,1)),device=device).clamp(.75,6)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=pw,reduction='none')
    from src.frozen_view_head import metric_label_weights
    loss_weights=(metric_label_weights(torch.from_numpy(y[tr])).to(device) if args.loss=='metric'
                  else torch.ones(11,device=device)/11)
    quality_index=TARGET_COLUMNS.index('OUTPUT:quality')
    defect_indices=[j for j in range(11) if j!=quality_index]
    near_good=(y[tr][:,defect_indices].sum(1)<=1)
    quality_normalizer=float(np.where(near_good,args.near_good_weight,1.).mean())
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda',init_scale=args.grad_scale);history=[]
    update_audit=OptimizerUpdateAudit(); sizes=microbatch_sizes(len(datasets[0]),args.batch_size)
    print('TRAINABLE',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    for epoch in range(epochs_to_run):
        model.train();model.backbone.eval();optimizer.zero_grad(set_to_none=True)
        tracked=next(p for p in model.backbone.parameters() if p.requires_grad)
        before=tracked.detach().clone() if args.smoke_steps else None
        pool_tracked={}
        frozen_tracked={}
        if args.smoke_steps and args.unfreeze_pool:
            pool_tracked={n:(p,p.detach().cpu().clone()) for n,p in model.backbone.attn_pool.named_parameters()}
            frozen_tracked={n:(p,p.detach().cpu().clone()) for n,p in model.backbone.named_parameters() if not p.requires_grad}
        steps=min(args.smoke_steps,len(train)) if args.smoke_steps else len(train);running=0.;started=time.time()
        for step,batch in enumerate(train):
            if step>=steps:break
            targets=batch['target'].to(device)
            element_loss=criterion(model(batch['images'].to(device),batch['geometry'].to(device)),targets)
            quality_factors=(torch.tensor([quality_weight_lookup[str(item)] for item in batch['item_id']],device=device,dtype=element_loss.dtype)
                if quality_weight_lookup is not None else torch.where(targets[:,defect_indices].sum(1)<=1,args.near_good_weight,1.)/quality_normalizer)
            element_loss[:,quality_index]*=quality_factors
            loss=(element_loss*loss_weights).sum(1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            if len(targets)!=sizes[step]:raise ValueError("Actual microbatch size differs from declared loader")
            scaler.scale(loss*accumulation_weight(step,sizes[:steps],args.accumulation)).backward();running+=loss.item()
            if (step+1)%args.accumulation==0 or step+1==steps:
                scaler.unscale_(optimizer)
                if args.smoke_steps and (tracked.grad is None or not torch.isfinite(tracked.grad).all() or tracked.grad.abs().sum()==0):
                    raise FloatingPointError('Smoke check requires finite nonzero backbone gradients')
                if pool_tracked:
                    for name,(parameter,_) in pool_tracked.items():
                        if parameter.grad is None or not torch.isfinite(parameter.grad).all():raise FloatingPointError('Invalid pretrained pool gradient: '+name)
                    if sum(float(parameter.grad.abs().sum()) for parameter,_ in pool_tracked.values())==0:raise FloatingPointError('All pool gradients are zero')
                torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                before_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
                update_audit.record_scaler(before_scale,scaler.get_scale());optimizer.zero_grad(set_to_none=True)
            if (step+1)%100==0 or step+1==steps:
                print(f'epoch={epoch+1} step={step+1}/{steps} loss={running/(step+1):.5f} seconds={time.time()-started:.1f}',flush=True)
        update_audit.require_success()
        scheduler.step()
        if args.smoke_steps:
            if torch.equal(before,tracked.detach()):raise RuntimeError('Backbone weights did not change')
            print('BACKBONE_UPDATE_MAX',float((before-tracked.detach()).abs().max()),flush=True)
            if pool_tracked:
                changes={name:float((parameter.detach().cpu()-original).abs().max()) for name,(parameter,original) in pool_tracked.items()}
                if max(changes.values())==0:raise RuntimeError('Pretrained pool did not change')
                for name,(parameter,original) in frozen_tracked.items():
                    if parameter.grad is not None or not torch.equal(parameter.detach().cpu(),original):raise RuntimeError('Frozen backbone parameter changed: '+name)
                audit={'epoch':epoch+1,'pool_parameter_updates':changes,'frozen_parameters_checked':len(frozen_tracked),'scheduler_horizon':args.epochs,'executed_epoch_budget':epochs_to_run,'peak_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,'reserved_bytes':torch.cuda.max_memory_reserved() if device.type=='cuda' else 0}
                (out/'pool_smoke.json').write_text(json.dumps(audit,indent=2));print('POOL_SMOKE',json.dumps(audit),flush=True)
            print('SMOKE_OK peak_bytes',torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,flush=True);continue
    if not args.smoke_steps:
        update_audit.require_success()
        p=infer(model,valid,device,tta=False);a,r,t,metrics=optimize_quality_blend(y[va],p)
        history=[{'epoch':epochs_to_run,'metrics':metrics,'role':'fixed_final_only'}]
        (out/'history.json').write_text(json.dumps(history,indent=2));print('FINAL_VALID',history[-1],flush=True)
        state={k:v for k,v in saved.items() if k!='model'}
        state.update(model=model.state_dict(),training_contract_version=2,precision_contract=training_precision_contract(),optimizer_updates=update_audit.as_dict(),image_size=image_size,unfreeze_blocks=args.unfreeze_blocks,
            backbone=args.backbone,unfreeze_pool=args.unfreeze_pool,
            quality_alpha=a,quality_rule=r,thresholds=t,metrics=metrics,source_head=args.head,
            **final_epoch_metadata(saved['seed'],args.normal_flip,args.epochs,epochs_to_run),
            quality_sample_weights=quality_weight_provenance,
            note=('Single end-to-end image encoder + statistical geometry; same-fold task-trained warm start. '
                  'Fixed declared final epoch. OOF status requires separate proof that source-head fitting and '
                  'selection excluded this fold; this runner has not validated that lineage.'))
        torch.save(state,out/f'fold_{fold}.pt')
        pd.DataFrame(p,index=frame.iloc[va].item_id,columns=['p_'+c for c in TARGET_COLUMNS]).to_csv(out/f'oof_image_fold_{fold}.csv')
    print('FINISHED',out,flush=True)


if __name__=='__main__':main()
