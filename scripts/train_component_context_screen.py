"""Matched CPU heads: native whole context versus isolated component context."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
import torch

from src.component_context_head import ComponentContextHead
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble, cleaned_geometry
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.metrics import competition_score, enforce_quality_consistency
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels, ids_hash
from scripts.evaluate_dino_dense_depth_extended import transform_geometry


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def relation_tensor(value):
    valid = np.asarray(value['slot_valid'], bool)
    visual = np.asarray(value['visual_valid'], bool)
    relation = np.concatenate([
        value['slot_centroid'], value['slot_size'], value['slot_area_fraction'][:, None],
        value['occupancy'], valid[:, None], visual[:, None],
    ], axis=-1).astype(np.float32)
    if relation.shape != (9, 15) or not np.isfinite(relation).all() or (visual & ~valid).any():
        raise ValueError('Invalid component relation input')
    relation[~valid] = 0
    return relation


def load_inputs(config, ids, geometry, resource_mode):
    if resource_mode:
        root = Path(config['resource_output'])
        expected = config['resource_item_sha256']
    else:
        encoder_config = json.loads(Path(config['encoder_config']).read_text())
        root = Path(encoder_config['output']) / 'items'
        complete = json.loads((root.parent / 'complete.json').read_text())
        if (complete['status'] != 'completed' or complete['labels_read'] is not False
                or complete['fit_performed'] is not False or complete['rows'] != 3074
                or [row['item_id'] for row in complete['records']] != ids
                or complete['source_sha256'] != sha(config['encoder_runner'])
                or complete['input_sha256'] != encoder_config['input_sha256']):
            raise ValueError('Encoder completion lineage mismatch')
        expected = {row['item_id']: row['artifact_sha256'] for row in complete['records']}
    buffers = {key: [] for key in ('organizer', 'control', 'candidate', 'relation', 'slot_valid', 'visual_valid')}
    artifacts = {}
    for item in ids:
        path = root / (item + '.npz')
        artifacts[item] = sha(path)
        if artifacts[item] != expected[item]:
            raise ValueError('Embedding changed: ' + item)
        with np.load(path, allow_pickle=False) as value:
            if value['item_id'].item() != item:
                raise ValueError('Embedding ID mismatch')
            for key, source in [('organizer', 'organizer_features'), ('control', 'control_tokens'),
                                ('candidate', 'candidate_tokens'), ('slot_valid', 'slot_valid'),
                                ('visual_valid', 'visual_valid')]:
                buffers[key].append(value[source].copy())
            buffers['relation'].append(relation_tensor(value))
    tensors = {key: torch.from_numpy(np.stack(values).astype(bool if key.endswith('valid') else np.float32))
               for key, values in buffers.items()}
    tensors['geometry'] = torch.from_numpy(geometry)
    if not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError('Nonfinite model inputs')
    return tensors, artifacts


def arguments(tensors, arm, index):
    return [tensors[key][index] for key in ('organizer', arm, 'geometry', 'relation', 'slot_valid', 'visual_valid')]


@torch.inference_mode()
def predict(model, tensors, arm, indices):
    model.eval()
    return np.concatenate([torch.sigmoid(model(*arguments(tensors, arm, batch))).numpy()
                           for batch in indices.split(64)])


def evaluate(y, probability, prediction, recipe):
    q = recipe['quality']
    reconciled = enforce_quality_consistency(probability, q['alpha'], q['rule'])
    return {'score': competition_score(y, prediction),
            'raw_ap': average_precision_score(y, probability, average=None).tolist(),
            'reconciled_ap': average_precision_score(y, reconciled, average=None).tolist(),
            'label_f1': f1_score(y, prediction, average=None, zero_division=0).tolist()}


def run(config, config_path, mode):
    probe = mode == 'resource'
    output = Path(config['output']) / mode
    models = Path(config['models']) / mode
    if output.exists():
        raise FileExistsError('Fresh output required')
    if models.exists():
        raise FileExistsError('Fresh model output required')
    for path, expected in config['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input pin mismatch: ' + path)
    parts = json.loads(Path(config['manifest']).read_text())['parts']
    train, cal, screen = [parts[key]['ids'] for key in ('train', 'calibration', 'screen')]
    all_ids = train + cal + screen
    assert [len(train), len(cal), len(screen)] == [1553, 500, 1021] and len(set(all_ids)) == 3074
    ids = train[:16] if probe else all_ids
    assert config['epochs'] == 40 and config['seeds'] == [42, 43] and config['batch_size'] == 64
    scaler = json.loads(Path(config['preprocessing']).read_text())
    if scaler['fit_ids_sha256'] != ids_hash(train):
        raise ValueError('Geometry scaler did not fit exactly1553 training IDs')
    frame = cleaned_geometry(assemble(Path('data/AIC_data'), 'train')[0])
    geometry = transform_geometry(frame, ids, scaler)
    tensors, artifact_hashes = load_inputs(config, ids, geometry, probe)
    fit_ids = ids if probe else train
    y = read_fit_labels(config['labels'], fit_ids)
    target = torch.from_numpy(y)
    positive = target.sum(0)
    positive_weight = ((len(y) - positive) / positive.clamp_min(1)).sqrt().clamp(.75, 6)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    output.mkdir(parents=True)
    models.mkdir(parents=True)
    write(output / 'input_artifacts.json', artifact_hashes)
    write(output / 'preprocessing.json', scaler)
    write(output / 'runtime.json', {'device': 'CPU', 'threads': config['threads'], 'torch': torch.__version__,
                                   'config_sha256': sha(config_path), 'source_sha256': sha(__file__)})
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    records = []
    for seed in ([42] if probe else config['seeds']):
        torch.manual_seed(seed)
        initial = ComponentContextHead().state_dict()
        initial_path = models / f'initial_{seed}.pt'
        torch.save(initial, initial_path)
        initial_sha = sha(initial_path)
        orders_by_arm = []
        for arm in ('control', 'candidate'):
            torch.manual_seed(seed)
            model = ComponentContextHead()
            model.load_state_dict(initial, strict=True)
            # Re-seeding here also pairs dropout, independent of construction.
            torch.manual_seed(seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
            generator = torch.Generator().manual_seed(seed)
            first_parameter = next(model.parameters())
            before = first_parameter.detach().clone()
            updates = 0
            orders = []
            tick = time.monotonic()
            for epoch in range(3 if probe else config['epochs']):
                model.train()
                order = torch.randperm(len(fit_ids), generator=generator)
                orders.append(order.tolist())
                total = 0.
                for batch in order.split(config['batch_size']):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(*arguments(tensors, arm, batch)), target[batch])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    if not torch.isfinite(norm) or norm <= 0:
                        raise FloatingPointError('Invalid gradient norm')
                    optimizer.step()
                    updates += 1
                    total += float(loss.detach()) * len(batch)
                scheduler.step()
                if (epoch + 1) % 5 == 0 or probe:
                    progress = {'arm': arm, 'seed': seed, 'epoch': epoch + 1, 'updates': updates,
                                'train_loss': total / len(fit_ids), 'seconds': time.monotonic() - started}
                    write(output / 'progress.json', progress)
                    print(json.dumps(progress), flush=True)
            update = float((first_parameter.detach() - before).abs().max())
            if not np.isfinite(update) or update <= 0:
                raise ValueError('Sampled head parameter unchanged')
            ckpath = models / f'{arm}_{seed}.pt'
            torch.save({'model': model.state_dict(), 'fit_ids': fit_ids, 'preprocessing': scaler,
                        'config_sha256': sha(config_path), 'initial_sha256': initial_sha,
                        'seed': seed, 'arm': arm, 'updates': updates}, ckpath)
            indices = torch.arange(len(ids)) if probe else torch.arange(len(train), len(ids))
            probability = predict(model, tensors, arm, indices)
            restored = ComponentContextHead()
            restored.load_state_dict(torch.load(ckpath, weights_only=False)['model'], strict=True)
            replay = predict(restored, tensors, arm, indices)
            if not np.array_equal(probability, replay):
                raise ValueError('CPU checkpoint replay not exact')
            record = {'arm': arm, 'seed': seed, 'updates': updates, 'seconds': time.monotonic() - tick,
                      'checkpoint': str(ckpath),
                      'initial_sha256': initial_sha, 'checkpoint_sha256': sha(ckpath),
                      'sampled_parameter_update': update, 'raw_replay_max_abs': float(np.abs(probability - replay).max())}
            orders_by_arm.append(orders)
            write(output / f'{arm}_{seed}_orders.json', orders)
            if not probe:
                # Final-epoch predictions are fixed before reading calibration/screen labels.
                np.savez_compressed(output / f'{arm}_{seed}_raw.npz', item_id=np.asarray(cal + screen), probability=probability)
                yc = read_fit_labels(config['labels'], cal)
                recipe = fit_block_calibration_v2(yc, probability[:500], probability[:500, :10])
                binary = apply_block_calibration_v2(probability, probability[:, :10], recipe)
                replay_binary = apply_block_calibration_v2(replay, replay[:, :10], recipe)
                assert np.array_equal(binary, replay_binary)
                yh = read_fit_labels(config['labels'], screen)
                np.savez_compressed(output / f'{arm}_{seed}_predictions.npz', item_id=np.asarray(cal + screen),
                                    probability=probability, prediction=binary)
                write(output / f'{arm}_{seed}_calibration.json', recipe)
                record['screen'] = evaluate(yh, probability[500:], binary[500:], recipe)
            records.append(record)
        assert orders_by_arm[0] == orders_by_arm[1], 'Matched training orders differ'
    for path, expected in config['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input changed during training: ' + path)
    write(output / 'results.json', {'status': 'completed', 'mode': mode, 'records': records,
          'rows': len(ids), 'metric_measured': not probe, 'seconds': time.monotonic() - started,
          'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
          'input_sha256': config['input_sha256'], 'config_sha256': sha(config_path),
          'note': 'Resource has no calibration/score. Full matched comparison changes only group visual content; same organizer features, geometry, relation metadata, masks, initial weights and orders. Reused research screen, not independent LB.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['resource', 'full'], required=True)
    args = parser.parse_args()
    configuration = json.loads(Path(args.config).read_text())
    target_output = Path(configuration['output']) / args.mode
    if target_output.exists() or (Path(configuration['models']) / args.mode).exists():
        raise FileExistsError('Existing execution; refusing overwrite')
    try:
        run(configuration, args.config, args.mode)
    except BaseException as error:
        target_output.mkdir(parents=True, exist_ok=True)
        write(target_output / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc()})
        raise
