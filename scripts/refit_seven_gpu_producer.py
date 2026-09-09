"""Fixed-horizon, fit-ID-only image producers for nested historical-seven validation.
No calibration, held-label loading, epoch selection, or task-trained initialization.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import load_file
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict as MultiViewDataset
from src.model import MultiViewNet
from src.dino_stat_net_v2 import DinoStatNetV2 as DinoStatNet
from src.frozen_view_head_v2 import FrozenViewHeadV2 as FrozenViewHead
from src.paths import resolve_split_dir
from src.paths_v2 import build_file_index_strict as build_file_index
from src.training_contracts import microbatch_sizes, accumulation_weight, OptimizerUpdateAudit
from src.precision_contract import training_precision_contract, apply_precision_contract

from src.tabular_pipeline import assemble, cleaned_geometry, FeatureCleaner
from scripts.train_v2 import seed_everything, loader, infer
from src.nested_seven_contract import ids_sha256
from scripts.finetune_dinov2_v2 import cache_transform


from scripts.nested_seven_gpu_producer_v2 import sha,ids_hash,validate_ids,validate_runtime_recipe,read_fit_labels,load_external,warm_head


def authoritative_ids(path):
    ids=pd.read_csv(path,dtype={'item_id':str},usecols=['item_id']).item_id
    if ids.isna().any() or not ids.is_unique or ids.str.strip().eq('').any():raise ValueError('Invalid authoritative IDs')
    return ids.tolist()


def validate_refit_job(config,job):
    fit=authoritative_ids(config['labels']);pred=authoritative_ids(config['test_ids'])
    validate_ids(fit,pred)
    if len(fit)!=config.get('expected_train_rows',8964) or len(pred)!=config.get('expected_test_rows',669):raise ValueError('Unexpected full train/test cardinality')
    if job['fit_ids']!=fit or job['predict_ids']!=pred:raise ValueError('Full refit IDs/order differ from authoritative train/test')
    if job['fit_ids_sha256']!=ids_hash(fit) or job['predict_ids_sha256']!=ids_hash(pred):raise ValueError('Full refit ID hash mismatch')
    if job['seed']!=42:raise ValueError('Fixed validated seed42 required')
    if config.get('precision_contract')!=training_precision_contract():raise ValueError('Precision must equal validated training contract')
    return fit,pred


def joined_geometry(root,fit_ids,predict_ids,kind):
    frames=[]
    for split,ids in [('train',fit_ids),('test',predict_ids)]:
        if kind=='raw87_zero_fill':
            frame=pd.read_csv(root/f'{split}_features.csv',dtype={'item_id':str}).set_index('item_id').drop(columns=['feature_error'],errors='ignore')
        elif kind=='all_cleaned_fit_only':
            frame=cleaned_geometry(assemble(root,split)[0])
        else:raise ValueError(kind)
        if not frame.index.is_unique or frame.columns.duplicated().any() or set(frame.index)!=set(ids):raise ValueError('Full geometry IDs/schema mismatch: '+split)
        frames.append(frame.loc[ids])
    if list(frames[0].columns)!=list(frames[1].columns):raise ValueError('Train/test raw geometry column order differs')
    return pd.concat(frames,axis=0)


def fit_geometry_frame(frame,fit_ids,predict_ids,kind):
    frame=frame.loc[fit_ids+predict_ids]
    if kind=='raw87_zero_fill':
        frame=frame.replace([np.inf,-np.inf],0).fillna(0).astype(np.float32);columns=frame.columns.tolist();median=np.zeros(len(columns),np.float32);dropped={}
    elif kind=='all_cleaned_fit_only':
        cleaner=FeatureCleaner().fit(frame.loc[fit_ids]);frame=cleaner.transform(frame)
        columns=cleaner.columns;dropped=cleaner.dropped;median=frame.loc[fit_ids].median().fillna(0).to_numpy()
        frame=frame.fillna(pd.Series(median,index=columns)).astype(np.float32)
    else:raise ValueError(kind)
    raw=frame.to_numpy(np.float32);mean=raw[:len(fit_ids)].mean(0);std=raw[:len(fit_ids)].std(0).clip(1e-6)
    values=(raw-mean)/std
    if kind=='all_cleaned_fit_only':values=np.clip(values,-10,10)
    if not np.isfinite(values).all():raise ValueError('Invalid standardized geometry')
    return values,dict(columns=columns,median=median,mean=mean,std=std,dropped=dropped,kind=kind,fit_ids_sha256=ids_hash(fit_ids))


def prepare_geometry(root,fit_ids,predict_ids,kind):
    return fit_geometry_frame(joined_geometry(root,fit_ids,predict_ids,kind),fit_ids,predict_ids,kind)


def image_indices(root,fit_ids,predict_ids):
    train=build_file_index(resolve_split_dir(root,'train'),'.png');test=build_file_index(resolve_split_dir(root,'test'),'.png')
    if set(train)&set(test):raise ValueError('Train/test image ID collision')
    index={**train,**test}
    if any(i not in index or not index[i].is_file() for i in fit_ids+predict_ids):raise FileNotFoundError('Missing full-refit PNG')
    return index


def validated_accumulation_divisor(kind,step,steps,accumulation):
    if kind=='convnext':return accumulation
    if kind=='partial_vit':return min(accumulation,steps-(step//accumulation)*accumulation)
    raise ValueError('Unknown validated image model kind')


_OWNED_OUTPUT=None

def require_fresh_directory(path):
    path=Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError('Refit requires an empty/fresh output directory: '+str(path))


def main(config_path, job_path):
    global _OWNED_OUTPUT
    config=json.loads(Path(config_path).read_text());job=json.loads(Path(job_path).read_text())
    recipes_path=config['gpu_recipe_file'];recipes=json.loads(Path(recipes_path).read_text());recipe=recipes['recipes'][job['source']]
    validate_runtime_recipe(recipe)
    pins=config.get('input_sha256',config.get('source_hashes',{}))
    if not pins or 'scripts/refit_seven_gpu_producer.py' not in pins:raise ValueError('New refit source pins required')
    for path,digest in pins.items():
        if sha(path)!=digest:raise ValueError('Refit source/input mismatch: '+path)
    if sha(recipes_path)!=config['gpu_recipes_sha256']:raise ValueError('Refit recipes changed')
    validated=Path(config['validated_gpu_recipe_file'])
    if sha(validated)!=config['validated_gpu_recipe_sha256']:raise ValueError('Validated recipe lineage changed')
    if recipe!=json.loads(validated.read_text())['recipes'][job['source']]:raise ValueError('Refit recipe differs from validated producer')
    fit_ids,predict_ids=validate_refit_job(config,job)
    out, checkpoint_dir = Path(job['output_dir']), Path(job['checkpoint_dir'])
    require_fresh_directory(out);require_fresh_directory(checkpoint_dir)
    if not out.resolve().is_relative_to(Path(config['report']).resolve()):
        raise ValueError('Output must be inside registered report root')
    if not checkpoint_dir.resolve().is_relative_to(Path(config['model_root']).resolve()):
        raise ValueError('Checkpoint must be inside registered model root')
    if not str(checkpoint_dir.resolve()).startswith('/mnt/c/'):
        raise ValueError('GPU checkpoints must use the external Windows volume')
    out.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with (out/'.run_claim').open('x') as claim:claim.write(str(os.getpid())+'\n')
    _OWNED_OUTPUT=out
    checkpoint = checkpoint_dir / 'last.pt'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    started = time.monotonic(); seed = int(job['seed']); seed_everything(seed)
    torch.set_num_threads(int(config.get('gpu_cpu_threads', 2)))
    device = torch.device('cuda'); torch.cuda.reset_peak_memory_stats()
    root = Path(config.get('data_root', 'data/AIC_data'))
    y = read_fit_labels(Path(config.get('labels', root/'train.csv')), fit_ids)
    geometry, scaler_state = prepare_geometry(root,fit_ids,predict_ids,recipe['geometry'])
    history = []
    def record(stage, epoch, loss):
        row = dict(stage=stage, epoch=epoch, loss=loss, seconds=time.monotonic()-started)
        history.append(row); (out / 'progress.json').write_text(json.dumps(row, indent=2)); print(row, flush=True)
    if recipe['kind'] == 'partial_vit':
        head_state = warm_head(recipe, fit_ids, geometry[:len(fit_ids)], y, seed, device, record)
        # Historical fine-tune is a fresh process: explicitly reset all RNG state.
        seed_everything(seed)
        model = DinoStatNet(geometry.shape[1], recipe['image_size'], pretrained=False,
                            unfreeze_blocks=4, backbone=recipe['backbone']).to(device)
        load_external(model.backbone, recipe); model.head.load_state_dict(head_state)
        del head_state
        groups = [{'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 1e-5},
                  {'params': model.head.parameters(), 'lr': 5e-5}]
    else:
        model = MultiViewNet(geometry.shape[1], len(TARGET_COLUMNS), recipe['backbone'], pretrained=False).to(device, memory_format=torch.channels_last)
        load_external(model.backbone, recipe)
        groups = [{'params': model.backbone.parameters(), 'lr': recipe['lr']*.2},
                  {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')], 'lr': recipe['lr']}]
    image_index = image_indices(root,fit_ids,predict_ids)
    if any(i not in image_index or not image_index[i].is_file() for i in fit_ids + predict_ids):
        raise FileNotFoundError('Missing requested PNG')
    geometry_frame = pd.DataFrame(geometry, columns=scaler_state['columns']); geometry_frame.insert(0, 'item_id', fit_ids + predict_ids)
    geometry_frame = geometry_frame.drop_duplicates('item_id')
    train_frame = pd.DataFrame(y, columns=TARGET_COLUMNS); train_frame.insert(0, 'item_id', fit_ids)
    prediction_frame = pd.DataFrame({'item_id': predict_ids})  # Deliberately no target columns.
    train_ds = MultiViewDataset(train_frame, image_index, geometry_frame, recipe['image_size'],
                                train=recipe['kind']=='convnext', normal_flip_mode=recipe['normal_flip'])
    prediction_ds = MultiViewDataset(prediction_frame, image_index, geometry_frame, recipe['image_size'], train=False)
    if recipe['kind'] == 'partial_vit':
        transform = cache_transform(json.loads((Path(recipe['cache'])/'config.json').read_text()))
        train_ds.transform = transform; prediction_ds.transform = transform
    batches = loader(train_ds, recipe['batch_size'], int(config.get('gpu_workers', 2)), True, seed)
    evaluation = loader(prediction_ds, recipe['batch_size'], int(config.get('gpu_workers', 2)), False, seed)
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['epochs'])
    positive = torch.from_numpy(y).sum(0)
    pw = ((len(y)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = torch.amp.GradScaler('cuda', init_scale=recipe['grad_scale'])
    accumulation = recipe['accumulation']
    optimizer_updates = 0; skipped_updates = 0
    update_audit=OptimizerUpdateAudit(); sizes=microbatch_sizes(len(train_ds),recipe["batch_size"])
    for epoch in range(recipe['epochs']):
        model.train()
        if recipe['kind'] == 'partial_vit': model.backbone.eval()
        optimizer.zero_grad(set_to_none=True); total = 0.
        step_times=[]
        for step, batch in enumerate(batches):
            torch.cuda.synchronize(); step_started=time.monotonic()
            images, g, target = (batch[k].to(device) for k in ('images','geometry','target'))
            if recipe['kind'] == 'convnext':
                with torch.amp.autocast('cuda'):
                    loss = criterion(model(images,g),target)
                pass  # Exact original model loss below uses declared microbatch divisor.
            else:
                loss = criterion(model(images,g),target)
                pass
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite image loss')
            if len(target)!=sizes[step]:raise ValueError("Actual microbatch size differs from declared loader")
            divisor=validated_accumulation_divisor(recipe['kind'],step,len(batches),accumulation)
            scaler.scale(loss/divisor).backward(); total += loss.item()
            if (step+1)%accumulation==0 or step+1==len(batches):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                scale_before=scaler.get_scale(); scaler.step(optimizer); scaler.update()
                update_audit.record_scaler(scale_before,scaler.get_scale())
                skipped_updates=update_audit.skipped; optimizer_updates=update_audit.successful
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); step_times.append(time.monotonic()-step_started)
            if (step+1)%64==0: record('image_progress',epoch+1,total/(step+1))
        update_audit.require_success()
        scheduler.step(); record('image',epoch+1,total/len(batches))
    model.eval()
    update_audit.require_success()
    if optimizer_updates<1:raise RuntimeError('No successful optimizer update before inference')
    # Existing inference helper is no-grad/eval; legacy ConvNeXt averages logits of both reflections.
    p = infer(model, evaluation, device, tta=recipe['tta']!='none', tta_mode=recipe['tta'])
    if p.shape != (len(predict_ids),11) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid output probabilities')
    if recipe['kind'] == 'partial_vit':
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        state = {k:v.detach().cpu() for k,v in model.state_dict().items() if k in names}
        state_kind = 'trainable_delta_over_pinned_pretrained'
    else:
        state = {k:v.detach().cpu() for k,v in model.state_dict().items()}; state_kind = 'full'
    torch.save(dict(model=state, state_kind=state_kind, recipe=recipe, preprocessing=scaler_state,
                    training_contract_version=2,accumulation_policy='validated_r02_microbatch_means',precision_contract=training_precision_contract(),
                    training_ids=fit_ids, predict_ids=predict_ids, seed=seed, columns=TARGET_COLUMNS,
                    outer=None, inner=None, role='full_refit',
                    epochs=recipe['epochs'], warm_epochs=recipe.get('warm_epochs',0)), checkpoint)
    np.savez_compressed(out/'predictions.npz', item_id=np.asarray(predict_ids,dtype=str), probability=p.astype(np.float32))
    probability_csv=pd.DataFrame(p.astype(np.float32),columns=['p_'+c for c in TARGET_COLUMNS]);probability_csv.insert(0,'item_id',predict_ids);probability_csv.to_csv(out/'probabilities.csv',index=False)
    report = dict(status='completed',training_contract_version=2,accumulation_policy='validated_r02_microbatch_means',precision_contract=training_precision_contract(),job_id=job['id'], source=job['source'], recipe=recipe,
                  source_sha256=sha(__file__), recipe_sha256=sha(recipes_path), config_sha256=sha(config_path), job_sha256=sha(job_path),
                  train_ids_sha256=ids_hash(fit_ids), predict_ids_sha256=ids_hash(predict_ids),
                  train_rows=len(fit_ids), predict_rows=len(predict_ids), training_ids=fit_ids, predict_ids=predict_ids,
                  epochs=recipe['epochs'], warm_epochs=recipe.get('warm_epochs',0), seed=seed,
                  optimizer_updates=optimizer_updates, skipped_updates=skipped_updates,
                  outer=None, inner=None, role='full_refit',
                  seconds=time.monotonic()-started, cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                  checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), state_kind=state_kind,
                  predictions_sha256=sha(out/'predictions.npz'),probabilities_csv_sha256=sha(out/'probabilities.csv'),columns=TARGET_COLUMNS,
                  history=history, preprocessing_fit_ids_sha256=scaler_state['fit_ids_sha256'],
                  held_labels_used=False,test_labels_read=False,full_training_rows=len(fit_ids),checkpoint_selection='fixed_last', runtime={'torch':torch.__version__})
    (out/'fit_report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--job',required=True);args=ap.parse_args()
    try:main(args.config,args.job)
    except Exception as error:
        import traceback
        if _OWNED_OUTPUT is not None:
            with (_OWNED_OUTPUT/'failure.json').open('x') as failure:
                failure.write(json.dumps(dict(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
        raise
