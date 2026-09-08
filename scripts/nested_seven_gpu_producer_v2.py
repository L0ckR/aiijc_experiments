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
from src.nested_seven_contract import validate_plan, validate_job, ids_sha256
from scripts.finetune_dinov2_v2 import cache_transform


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ids_hash(ids):
    return ids_sha256(list(ids))


def validate_ids(fit, predict):
    if not fit or not predict or len(set(fit)) != len(fit) or len(set(predict)) != len(predict):
        raise ValueError('Nonempty unique fit/predict IDs required')
    if set(fit) & set(predict):
        raise ValueError('Fit and prediction IDs overlap')


def validate_runtime_recipe(recipe):
    for key in ('epochs','batch_size','accumulation'):
        if type(recipe.get(key)) is not int or recipe[key]<1:raise ValueError('Positive integer recipe '+key+' required')
    if type(recipe.get('warm_epochs',0)) is not int or recipe.get('warm_epochs',0)<0:raise ValueError('Nonnegative integer warm_epochs required')
    if recipe.get('tta') not in ('none','legacy','foreground') or recipe.get('normal_flip') not in ('none','legacy','foreground'):
        raise ValueError('Explicit valid TTA/reflection modes required')


def read_fit_labels(path, fit_ids):
    # Only requested rows enter any numeric target array; prediction targets are discarded.
    pieces = []
    keep = set(fit_ids)
    for chunk in pd.read_csv(path, dtype={'item_id': str}, chunksize=1024):
        pieces.append(chunk.loc[chunk.item_id.isin(keep), ['item_id', *TARGET_COLUMNS]])
    labels = pd.concat(pieces).set_index('item_id')
    if not labels.index.is_unique or set(labels.index) != keep:
        raise ValueError('Fit labels must exist exactly once')
    y = labels.loc[fit_ids, TARGET_COLUMNS].to_numpy(np.float32)
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Nonbinary fit labels')
    return y


def prepare_geometry(root, fit_ids, predict_ids, kind):
    ids = fit_ids + predict_ids
    if kind == 'raw87_zero_fill':
        frame = pd.read_csv(root / 'train_features.csv', dtype={'item_id': str}).set_index('item_id')
        frame = frame.drop(columns=['feature_error'], errors='ignore')
        if not frame.index.is_unique:
            raise ValueError('Duplicate geometry IDs')
        frame = frame.loc[ids].replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32)
        columns = frame.columns.tolist()
        median = np.zeros(len(columns), np.float32)
        dropped = {}
    elif kind == 'all_cleaned_fit_only':
        frame, _, _ = assemble(root, 'train')
        frame = cleaned_geometry(frame).loc[ids]
        cleaner = FeatureCleaner().fit(frame.iloc[:len(fit_ids)])
        frame = cleaner.transform(frame)
        columns, dropped = cleaner.columns, cleaner.dropped
        median = frame.iloc[:len(fit_ids)].median().fillna(0).to_numpy()
        frame = frame.fillna(pd.Series(median, index=columns)).astype(np.float32)
    else:
        raise ValueError(kind)
    values = frame.to_numpy(np.float32)
    mean = values[:len(fit_ids)].mean(0)
    std = values[:len(fit_ids)].std(0).clip(1e-6)
    values = (values - mean) / std
    if kind == 'all_cleaned_fit_only':
        values = np.clip(values, -10, 10)
    if not np.isfinite(values).all():
        raise ValueError('Invalid geometry')
    return values, dict(columns=columns, median=median, mean=mean, std=std, dropped=dropped,
                        kind=kind, fit_ids_sha256=ids_hash(fit_ids))


def load_external(backbone, recipe):
    if sha(recipe['pretrained_path']) != recipe['pretrained_sha256']:
        raise ValueError('Pretrained weight hash mismatch')
    state = load_file(recipe['pretrained_path'], device='cpu')
    if recipe['kind'] == 'convnext':
        # External classification head is not used by timm num_classes=0.
        state = {k: v for k, v in state.items() if k not in ('head.fc.weight', 'head.fc.bias')}
    if recipe['backbone'].startswith('vit_base_patch14_dinov2'):
        # Official timm pretrained path resamples 518px positional embeddings to336px.
        from timm.models.vision_transformer import checkpoint_filter_fn
        state = checkpoint_filter_fn(state, backbone)
    backbone.load_state_dict(state, strict=True)


def warm_head(recipe, fit_ids, geometry, y, seed, device, record):
    cache = Path(recipe['cache'])
    ids = pd.read_csv(cache / 'train_ids.csv', dtype={'item_id': str}).item_id.tolist()
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate frozen feature IDs')
    positions = {x: i for i, x in enumerate(ids)}
    x = np.array(np.load(cache / 'train.npy', mmap_mode='r')[[positions[i] for i in fit_ids]], dtype=np.float32)
    if x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError('Invalid frozen six-view descriptors')
    model = FrozenViewHead(x.shape[-1], geometry.shape[1]).to(device)
    batches = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(geometry), torch.from_numpy(y)),
                         batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['warm_epochs'])
    positive = torch.from_numpy(y).sum(0)
    pw = ((len(y)-positive)/positive.clamp_min(1)).sqrt().clamp(.75, 6).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for epoch in range(recipe['warm_epochs']):
        model.train(); total = 0.
        for a, g, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(a.to(device), g.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Warm loss nonfinite')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += loss.item()
        scheduler.step(); record('warm', epoch + 1, total / len(batches))
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def main(config_path, job_path, resource_probe=False):
    config = json.loads(Path(config_path).read_text()); job = json.loads(Path(job_path).read_text())
    if config.get('training_contract_version') != 2: raise ValueError('Version2 requires a new explicitly registered training_contract_version=2 master')
    recipes_path = config.get('gpu_recipe_file', 'experiments/ensembles/reports/20260908_nested_seven_producers_r01/gpu_recipes.json')
    recipes = json.loads(Path(recipes_path).read_text()); recipe = recipes['recipes'][job['source']]
    validate_runtime_recipe(recipe)
    required_v2={'scripts/nested_seven_gpu_producer_v2.py','scripts/train_v2.py','scripts/finetune_dinov2_v2.py','src/training_contracts.py','src/frozen_view_head_v2.py','src/dino_stat_net_v2.py','src/data_v2.py','src/paths_v2.py','src/precision_contract.py'}
    if not required_v2.issubset(recipes['source_hashes']):raise ValueError('New version2 numerical dependencies must be pinned in source_hashes')
    for path, digest in recipes['source_hashes'].items():
        if sha(path) != digest:
            raise ValueError('Source/input pin mismatch: ' + path)
    if config.get('gpu_recipes_sha256') and sha(recipes_path) != config['gpu_recipes_sha256']:
        raise ValueError('Recipe pin mismatch')
    plan = json.loads(Path(config['splits']).read_text()); validate_plan(plan); validate_job(job, plan)
    fit_ids, predict_ids = list(job['fit_ids']), list(job['predict_ids'])
    validate_ids(fit_ids, predict_ids)
    if resource_probe:
        fit_ids = fit_ids[:16]; predict_ids = fit_ids.copy()
        recipe = dict(recipe, warm_epochs=1, epochs=1)
    out, checkpoint_dir = Path(job['output_dir']), Path(job['checkpoint_dir'])
    if any((out/name).exists() for name in ('fit_report.json','predictions.npz','resource_report.json')):
        raise FileExistsError('Completed artifacts already exist')
    if not out.resolve().is_relative_to(Path(config['report']).resolve()):
        raise ValueError('Output must be inside registered report root')
    if not checkpoint_dir.resolve().is_relative_to(Path(config['model_root']).resolve()):
        raise ValueError('Checkpoint must be inside registered model root')
    if not str(checkpoint_dir.resolve()).startswith('/mnt/c/'):
        raise ValueError('GPU checkpoints must use the external Windows volume')
    out.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / 'last.pt'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    started = time.monotonic(); seed = int(job['seed']); seed_everything(seed)
    torch.set_num_threads(int(config.get('gpu_cpu_threads', 2)))
    device = torch.device('cuda'); torch.cuda.reset_peak_memory_stats()
    root = Path(config.get('data_root', 'data/AIC_data'))
    y = read_fit_labels(Path(config.get('labels', root/'train.csv')), fit_ids)
    geometry, scaler_state = prepare_geometry(root, fit_ids, [] if resource_probe else predict_ids, recipe['geometry'])
    if resource_probe: geometry = np.concatenate([geometry, geometry])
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
    image_index = build_file_index(resolve_split_dir(root, 'train'), '.png')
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
            if resource_probe and step >= 4: break
            torch.cuda.synchronize(); step_started=time.monotonic()
            images, g, target = (batch[k].to(device) for k in ('images','geometry','target'))
            if recipe['kind'] == 'convnext':
                with torch.amp.autocast('cuda'):
                    loss = criterion(model(images,g),target)
                pass  # Window sample weighting is shared below.
            else:
                loss = criterion(model(images,g),target)
                pass
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite image loss')
            if len(target)!=sizes[step]:raise ValueError("Actual microbatch size differs from declared loader")
            effective_sizes=sizes[:min(4,len(sizes))] if resource_probe else sizes
            scaler.scale(loss*accumulation_weight(step,effective_sizes,accumulation)).backward(); total += loss.item()
            if (step+1)%accumulation==0 or step+1==len(batches) or (resource_probe and step==min(4,len(batches))-1):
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
    if resource_probe:
        torch.cuda.synchronize(); infer_started=time.monotonic()
        p=infer(model,evaluation,device,tta=recipe['tta']!='none',tta_mode=recipe['tta'])
        torch.cuda.synchronize()
        if p.shape != (len(predict_ids),11) or not np.isfinite(p).all(): raise ValueError('Resource output invalid')
        report=dict(status='completed',training_contract_version=2,precision_contract=training_precision_contract(),resource_only=True, source=job['source'], source_sha256=sha(__file__),
                    recipe_sha256=sha(recipes_path), config_sha256=sha(config_path), job_sha256=sha(job_path),
                    fit_ids=fit_ids, fit_ids_sha256=ids_hash(fit_ids), labels_used_only_for_training=True,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated(), step_seconds=step_times,
                    inference_seconds=time.monotonic()-infer_started, seconds=time.monotonic()-started,
                    epochs_not_a_full_fit=True, weights_saved=False, evaluation_metrics_computed=False,
                    optimizer_updates=optimizer_updates, skipped_updates=skipped_updates,
                    finite_update_pass=optimizer_updates>0)
        (out/'resource_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(report,flush=True); return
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
                    training_contract_version=2,precision_contract=training_precision_contract(),
                    training_ids=fit_ids, predict_ids=predict_ids, seed=seed, columns=TARGET_COLUMNS,
                    outer=job['outer'], inner=job.get('inner'), role=job['role'],
                    epochs=recipe['epochs'], warm_epochs=recipe.get('warm_epochs',0)), checkpoint)
    np.savez_compressed(out/'predictions.npz', item_id=np.asarray(predict_ids,dtype=str), probability=p.astype(np.float32))
    report = dict(status='completed',training_contract_version=2,precision_contract=training_precision_contract(),job_id=job['id'], source=job['source'], recipe=recipe,
                  source_sha256=sha(__file__), recipe_sha256=sha(recipes_path), config_sha256=sha(config_path), job_sha256=sha(job_path),
                  train_ids_sha256=ids_hash(fit_ids), predict_ids_sha256=ids_hash(predict_ids),
                  train_rows=len(fit_ids), predict_rows=len(predict_ids), training_ids=fit_ids, predict_ids=predict_ids,
                  epochs=recipe['epochs'], warm_epochs=recipe.get('warm_epochs',0), seed=seed,
                  optimizer_updates=optimizer_updates, skipped_updates=skipped_updates,
                  outer=job['outer'], inner=job.get('inner'), role=job['role'],
                  seconds=time.monotonic()-started, cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                  checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), state_kind=state_kind,
                  predictions_sha256=sha(out/'predictions.npz'), columns=TARGET_COLUMNS,
                  history=history, preprocessing_fit_ids_sha256=scaler_state['fit_ids_sha256'],
                  held_labels_used=False, checkpoint_selection='fixed_last', runtime={'torch':torch.__version__})
    (out/'fit_report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True); parser.add_argument('--job',required=True)
    parser.add_argument('--resource-probe',action='store_true')
    args=parser.parse_args()
    try:
        main(args.config,args.job,args.resource_probe)
    except Exception as error:
        import traceback
        job=json.loads(Path(args.job).read_text()); out=Path(job['output_dir']); out.mkdir(parents=True,exist_ok=True)
        (out/'failure.json').write_text(json.dumps(dict(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
        raise
