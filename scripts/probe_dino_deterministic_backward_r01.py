"""Two fresh, seeded one-update replicas; training rows only, no metric fitting."""
import argparse
import gc
import os
import time
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from timm.layers import set_reentrant_ckpt

from scripts.train_dino_duration_large_r01 import split_ids, same_preprocessing
from scripts.train_dino_dense_depth_screen import make_model, sha, js
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels
from scripts.finetune_dinov2_v2 import cache_transform
from scripts.train_v2 import seed_everything, loader
from src.config import TARGET_COLUMNS
from src.data_v2 import MultiViewDatasetStrict
from src.precision_contract import training_precision_contract, apply_precision_contract
from src.tabular_pipeline import assemble, cleaned_geometry
from src.training_contracts import accumulation_weight, microbatch_sizes


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_sha(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + b'\0' + tensor_sha(value).encode())
    return digest.hexdigest()


def main(config_path):
    spec = json.loads(config_path.read_text())
    seed=int(spec['seed']); assert seed in (42,43)
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    out = Path(spec['output'])
    if out.exists():
        raise FileExistsError('fresh diagnostic output required')
    c = json.loads(Path(spec['source_config']).read_text())
    for path, digest in spec['input_sha256'].items():
        assert sha(path) == digest, path
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=False)
    started=time.monotonic()
    set_reentrant_ckpt(False)
    train, calibration, held = split_ids(c)
    y = read_fit_labels(c['labels'], train)
    sc = json.loads(Path(c['preprocessing_source']).read_text())
    frame = cleaned_geometry(assemble(Path('data/AIC_data'), 'train')[0])
    g = transform_geometry(frame, train + calibration + held, sc)
    geo = pd.DataFrame(g, columns=sc['columns'])
    geo.insert(0, 'item_id', train + calibration + held)
    table = pd.DataFrame(y, columns=TARGET_COLUMNS)
    table.insert(0, 'item_id', train)
    images = {i: Path(c['image_root']) / (i + '.png') for i in train + calibration + held}
    dataset = MultiViewDatasetStrict(table, images, geo, 336, False, 'none')
    dataset.transform = cache_transform(json.loads(Path(c['cache_config']).read_text()))
    pw = torch.tensor(np.sqrt((len(y) - y.sum(0)) / np.maximum(y.sum(0), 1)).clip(.75, 6), dtype=torch.float32, device='cuda')
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    warm = torch.load(Path(c['source_models']) / f'warm_{seed}.pt', map_location='cpu', weights_only=False)
    assert warm['train_ids'] == train and same_preprocessing(warm['preprocessing'], sc)
    baseline = next(x for x in json.loads(Path(c['source_results']).read_text())['records'] if x['arm'] == f'depth4_seed{seed}')
    order = json.loads((Path(c['source_report']) / f'depth4_seed{seed}_orders.json').read_text())[0]
    sizes = microbatch_sizes(len(train), 2)
    out.mkdir(parents=True)
    records = []
    for replica in range(2):
        seed_everything(seed); apply_precision_contract(training_precision_contract())
        model = make_model(c, 4, warm['model'])
        initial_sha = model_sha(model)
        seed_everything(seed); apply_precision_contract(training_precision_contract())
        batches = loader(dataset, 2, 2, True, seed)
        optimizer = torch.optim.AdamW([{'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 1e-5}, {'params': model.head.parameters(), 'lr': 5e-5}], weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        model.train(); model.backbone.eval(); optimizer.zero_grad(set_to_none=True)
        batch_records = []
        iterator = iter(batches)
        for step in range(4):
            batch = next(iterator)
            assert batch['item_id'] == order[2 * step:2 * step + 2]
            before_rng = tensor_sha(torch.cuda.get_rng_state())
            logits = model(batch['images'].cuda(non_blocking=True), batch['geometry'].cuda(non_blocking=True))
            loss = criterion(logits, batch['target'].cuda(non_blocking=True))
            scaler.scale(loss * accumulation_weight(step, sizes, 4)).backward()
            batch_records.append({'images_sha256': tensor_sha(batch['images']), 'geometry_sha256': tensor_sha(batch['geometry']), 'labels_sha256': tensor_sha(batch['target']), 'cuda_rng_before_sha256': before_rng, 'loss': float(loss.detach()), 'logits_sha256': tensor_sha(logits)})
        scaler.unscale_(optimizer)
        block_norms = {}
        for block in range(8, 12):
            grads = [p.grad.detach() for p in model.backbone.blocks[block].parameters() if p.requires_grad and p.grad is not None]
            assert grads and all(torch.isfinite(value).all() for value in grads)
            block_norms[str(block)] = float(torch.sqrt(sum(value.float().square().sum() for value in grads)))
        gradient_hashes = {name: tensor_sha(p.grad) for name, p in model.named_parameters() if p.grad is not None}
        sampled_name, sampled_parameter = next(iter(model.backbone.blocks[8].named_parameters()))
        before = sampled_parameter.detach().clone()
        clip_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5))
        scale_before = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        assert scaler.get_scale() >= scale_before
        observed = {'block_gradient_norms': block_norms, 'sampled_parameter': 'backbone.blocks.8.' + sampled_name, 'parameter_max_update': float((sampled_parameter.detach() - before).abs().max())}
        record = {'replica': replica, 'initial_model_sha256': initial_sha, 'batches': batch_records, 'first_update': observed, 'historical_first_update': baseline['first_update'], 'historical_dictionary_exact': observed == baseline['first_update'], 'block_norm_absolute_difference': {key: abs(value - baseline['first_update']['block_gradient_norms'][key]) for key, value in block_norms.items()}, 'gradient_sha256': gradient_hashes, 'clip_norm': clip_norm, 'post_update_model_sha256': model_sha(model), 'precision_contract': training_precision_contract(), 'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled(), 'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'), 'seed':seed, 'peak_allocated_bytes':torch.cuda.max_memory_allocated(), 'seconds':time.monotonic()-started}
        js(out / f'replica{replica}.json', record)
        records.append(record)
        print(json.dumps({key: value for key, value in record.items() if key not in ('batches', 'gradient_sha256')}), flush=True)
        del model, optimizer, scaler, batches, iterator, logits, loss, grads, before, sampled_parameter
        gc.collect(); torch.cuda.empty_cache()
    exact = (records[0]['initial_model_sha256'] == records[1]['initial_model_sha256'] and records[0]['batches'] == records[1]['batches'] and records[0]['gradient_sha256'] == records[1]['gradient_sha256'] and records[0]['post_update_model_sha256'] == records[1]['post_update_model_sha256'])
    js(out / 'results.json', {'status': 'passed' if exact else 'failed_exact_replay', 'seed':seed, 'all_forward_records_exact':records[0]['batches']==records[1]['batches'], 'seconds':time.monotonic()-started, 'deterministic_algorithms':True, 'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG'), 'records': records, 'same_initial_model': records[0]['initial_model_sha256'] == records[1]['initial_model_sha256'], 'same_batch_inputs_and_rng': all(all(a[k] == b[k] for k in ('images_sha256','geometry_sha256','labels_sha256','cuda_rng_before_sha256')) for a,b in zip(records[0]['batches'],records[1]['batches'])), 'all_gradient_hashes_exact': records[0]['gradient_sha256'] == records[1]['gradient_sha256'], 'post_update_models_exact': records[0]['post_update_model_sha256'] == records[1]['post_update_model_sha256'], 'config_sha256': sha(config_path), 'no_calibration_or_held_targets': True})
    assert exact, 'Deterministic train-only first-update replay failed; all observations saved'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True)
    main(parser.parse_args().config)
