"""Label-blind checkpoint replay for completed nested GPU producers; never fits."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scripts.refit_seven_gpu_producer import sha,load_external,validate_refit_job,joined_geometry
from src.nested_seven_contract import ids_sha256
from src.config import TARGET_COLUMNS
from src.model import MultiViewNet
from src.dino_stat_net_v2 import DinoStatNetV2 as DinoStatNet
from src.data_v2 import MultiViewDatasetStrict as MultiViewDataset
from src.paths import resolve_split_dir
from src.paths_v2 import build_file_index_strict as build_file_index
from src.precision_contract import apply_precision_contract
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.train_v2 import seed_everything,loader,infer
from scripts.finetune_dinov2_v2 import cache_transform


def apply_saved_state(model, state, state_kind):
    if state_kind=='full':
        model.load_state_dict(state,strict=True)
    elif state_kind=='trainable_delta_over_pinned_pretrained':
        expected={name for name,param in model.named_parameters() if param.requires_grad}
        if set(state)!=expected:
            raise ValueError('Trainable checkpoint keys differ from exact trainable architecture')
        incompatible=model.load_state_dict(state,strict=False)
        if incompatible.unexpected_keys or set(incompatible.missing_keys)!=set(model.state_dict())-expected:
            raise ValueError('Unexpected frozen-state restoration contract')
    else:
        raise ValueError('Unknown checkpoint state kind')


def transform_saved(frame, preprocessing):
    columns=preprocessing['columns']
    frame=frame.loc[:,columns]
    if preprocessing['kind']=='raw87_zero_fill':
        frame=frame.replace([np.inf,-np.inf],0).fillna(0).astype(np.float32)
    elif preprocessing['kind']=='all_cleaned_fit_only':
        frame=frame.replace([np.inf,-np.inf],np.nan).astype(float)
        frame=frame.fillna(pd.Series(preprocessing['median'],index=columns)).astype(np.float32)
    else: raise ValueError('Unknown preprocessing kind')
    values=(frame.to_numpy(np.float32)-preprocessing['mean'])/preprocessing['std']
    if preprocessing['kind']=='all_cleaned_fit_only': values=np.clip(values,-10,10)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite replay geometry')
    return values


def move_for_inference(model, kind, device='cuda'):
    if kind == 'convnext':
        return model.to(device=device, memory_format=torch.channels_last)
    return model.to(device=device)


def main(config_path,job_path,output,limit=16,atol=1e-6):
    start=time.monotonic();config=json.loads(Path(config_path).read_text());job=json.loads(Path(job_path).read_text())
    validate_refit_job(config,job)
    out=Path(output)
    if out.exists(): raise FileExistsError(out)
    report_path=Path(job['output_dir'])/'fit_report.json';report=json.loads(report_path.read_text())
    for field,path in [('source_sha256',config.get('gpu_runner','scripts/refit_seven_gpu_producer.py')),('recipe_sha256',config['gpu_recipe_file']),
                       ('config_sha256',config_path),('job_sha256',job_path),('checkpoint_sha256',report['checkpoint']),
                       ('predictions_sha256',Path(job['output_dir'])/'predictions.npz')]:
        if sha(path)!=report[field]:raise ValueError('Replay source mismatch '+field)
    if report['status']!='completed':raise ValueError('Incomplete producer')
    recipes=json.loads(Path(config['gpu_recipe_file']).read_text())
    for path,digest in config['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Source/input changed: '+path)
    saved=torch.load(report['checkpoint'],map_location='cpu',weights_only=False)
    if saved['training_ids']!=job['fit_ids'] or saved['predict_ids']!=job['predict_ids']:
        raise ValueError('Checkpoint training/predict IDs differ')
    if set(saved['training_ids'])&set(saved['predict_ids']):raise ValueError('Checkpoint fit leakage')
    if saved['preprocessing']['fit_ids_sha256']!=ids_sha256(job['fit_ids']):raise ValueError('Scaler fit mismatch')
    recipe=recipes['recipes'][job['source']]
    if recipe!=saved['recipe'] or recipe!=report['recipe'] or saved['columns']!=TARGET_COLUMNS:
        raise ValueError('Checkpoint recipe/schema mismatch')
    if saved['precision_contract']!=config['precision_contract'] or report['precision_contract']!=config['precision_contract']:raise ValueError('Saved precision mismatch')
    if saved['seed']!=job['seed'] or saved['role']!='full_refit':raise ValueError('Full-refit checkpoint metadata mismatch')
    if saved['epochs']!=recipe['epochs'] or saved['warm_epochs']!=recipe.get('warm_epochs',0):
        raise ValueError('Fixed horizon mismatch')
    ids=job['predict_ids'][:limit]
    if limit<1 or not ids:raise ValueError('Positive replay row limit required')
    root=Path(config.get('data_root','data/AIC_data'))
    frame=joined_geometry(root,job['fit_ids'],job['predict_ids'],recipe['geometry'])
    if not frame.index.is_unique:raise ValueError('Duplicate input IDs')
    geometry=transform_saved(frame.loc[ids],saved['preprocessing'])
    seed_everything(job['seed']);apply_precision_contract(saved['precision_contract']);torch.set_num_threads(config.get('gpu_cpu_threads',2));torch.cuda.reset_peak_memory_stats()
    if recipe['kind']=='partial_vit':
        model=DinoStatNet(geometry.shape[1],recipe['image_size'],pretrained=False,unfreeze_blocks=4,backbone=recipe['backbone'])
        load_external(model.backbone,recipe)
    else:
        model=MultiViewNet(geometry.shape[1],11,recipe['backbone'],pretrained=False)
    apply_saved_state(model,saved['model'],saved['state_kind'])
    model=move_for_inference(model,recipe['kind'])
    model.eval();del saved
    g=pd.DataFrame(geometry)
    g.insert(0,'item_id',ids)
    index=build_file_index(resolve_split_dir(root,'test'),'.png')
    ds=MultiViewDataset(pd.DataFrame({'item_id':ids}),index,g,recipe['image_size'],train=False)
    if recipe['kind']=='partial_vit':ds.transform=cache_transform(json.loads((Path(recipe['cache'])/'config.json').read_text()))
    batches=loader(ds,recipe['batch_size'],config.get('gpu_workers',2),False,job['seed'])
    p=infer(model,batches,torch.device('cuda'),tta=recipe['tta']=='legacy',tta_mode=recipe['tta'])
    with np.load(Path(job['output_dir'])/'predictions.npz',allow_pickle=False) as a:
        if a['item_id'].astype(str).tolist()!=job['predict_ids']:raise ValueError('Prediction order mismatch')
        expected=a['probability'][:len(ids)].copy()
    delta=np.abs(p-expected); passed=bool(np.allclose(p,expected,rtol=0,atol=atol))
    result=dict(status='completed',passed=passed,raw_max_abs=float(delta.max()),raw_atol=atol,raw_rtol=0,
                per_row_max_abs=delta.max(1).tolist(),exact=bool(np.array_equal(p,expected)),item_id=ids,
                source=job['source'],job_id=job['id'],source_sha256=sha(__file__),
                fit_report_sha256=sha(report_path),checkpoint_sha256=report['checkpoint_sha256'],
                predictions_sha256=report['predictions_sha256'],training_ids_sha256=ids_sha256(job['fit_ids']),
                labels_read=False,fit_performed=False,seconds=time.monotonic()-start,
                cuda_peak_bytes=torch.cuda.max_memory_allocated())
    out.mkdir(parents=True);(out/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(out/'replay.npz',item_id=np.asarray(ids,dtype=str),probability=p,reference=expected)
    print(result,flush=True)
    if not passed:raise RuntimeError('Raw checkpoint replay exceeds fixed tolerance')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--job',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=16);ap.add_argument('--atol',type=float,default=1e-6)
    args=ap.parse_args();main(args.config,args.job,args.output,args.limit,args.atol)
