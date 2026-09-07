"""Diagnose then fail-close replay the selected SigLIP heads on known 3,074 IDs.

This script deliberately has no code path for the extra 5,890 objects.  The
diagnostic compares the saved seed-42 warm state with the historical contiguous
batch-64 inference loop.  The gate mode reconstructs both seeds from the
historical training loop and only writes a checkpoint after raw and binary
parity pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path.cwd()))
from src.frozen_view_head import FrozenViewHead
from src.metrics import enforce_quality_consistency


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_historical_dropout(model: nn.Module, probability: float) -> None:
    """Mirror the explicit setter in screen_feature_ideas.py."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = probability


@torch.inference_mode()
def predict_contiguous_64(model: nn.Module, images: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([
        model(torch.from_numpy(images[start:start + 64]), torch.from_numpy(geometry[start:start + 64])).sigmoid().numpy()
        for start in range(0, len(images), 64)
    ])


@torch.inference_mode()
def predict_r01_split_49(model: nn.Module, images: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([
        model(torch.from_numpy(images[index]), torch.from_numpy(geometry[index])).sigmoid().numpy()
        for index in np.array_split(np.arange(len(images)), 49)
    ])


def load_known_3074(config: dict) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    manifest = json.loads(Path(config['manifest']).read_text())
    parts = [manifest['parts'][name]['ids'] for name in ('train', 'calibration', 'screen')]
    ids = sum(parts, [])
    if [len(part) for part in parts] != [1553, 500, 1021] or len(ids) != 3074 or len(set(ids)) != 3074:
        raise ValueError('manifest must be the fixed known 1553/500/1021 split')
    package = np.load(config['package'], allow_pickle=False)
    geometry = np.asarray(package['g'], dtype=np.float32)
    labels = np.asarray(package['y'], dtype=np.float32)
    if package['ids'].astype(str).tolist() != ids or geometry.shape != (3074, 766) or labels.shape != (3074, 11):
        raise ValueError('known package alignment mismatch')
    cache_ids = pd.read_csv(Path(config['cache']) / 'train_ids.csv', dtype={'item_id': str}).item_id
    positions = pd.Index(cache_ids).get_indexer(ids)
    if not cache_ids.is_unique or (positions < 0).any():
        raise ValueError('known cache IDs are missing or duplicated')
    images = np.asarray(np.load(Path(config['cache']) / 'train.npy', mmap_mode='r')[positions], dtype=np.float32)
    if images.shape != (3074, 6, 2304) or not np.isfinite(images).all() or not np.isfinite(geometry).all():
        raise ValueError('invalid known feature array')
    return ids, images, geometry, labels


def reference_and_binary(config: dict, seed: int, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = np.load(config['selected'][str(seed)], allow_pickle=False)
    reference = np.asarray(ref['probabilities'], dtype=np.float32)
    thresholds = np.asarray(ref['thresholds'], dtype=np.float32)
    alpha, rule = float(ref['alpha']), str(ref['rule'])
    binary = enforce_quality_consistency(probabilities, alpha, rule) >= thresholds
    reference_binary = enforce_quality_consistency(reference, alpha, rule) >= thresholds
    return reference, binary, reference_binary


def new_historical_model(seed: int) -> FrozenViewHead:
    # Exactly the initialization/default architecture used by screen_feature_ideas.py.
    torch.manual_seed(seed)
    model = FrozenViewHead(2304, 766)
    set_historical_dropout(model, .35)
    return model


def train_exact_historical(seed: int, images: np.ndarray, geometry: np.ndarray, labels: np.ndarray) -> FrozenViewHead:
    """Literal relevant training loop from screen_feature_ideas.py, fixed selected variant."""
    model = new_historical_model(seed)
    train = np.arange(1553)
    dataset = TensorDataset(torch.from_numpy(images[train]), torch.from_numpy(geometry[train]), torch.from_numpy(labels[train]))
    loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    positive = labels[train].sum(0)
    pos_weight = torch.from_numpy(np.sqrt((len(train) - positive) / np.maximum(positive, 1))).clamp(.75, 6)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
    for _ in range(8):
        model.train()
        for x, g, target in loader:
            optimizer.zero_grad(set_to_none=True)
            elementwise = criterion(model(x, g), target)
            loss = elementwise.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite historical loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        scheduler.step()
    return model


def diagnostic(config: dict, output: Path) -> dict:
    ids, images, geometry, _ = load_known_3074(config)
    model = new_historical_model(42)
    state = torch.load(config['warm42'], map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    split49 = predict_r01_split_49(model, images, geometry)
    contiguous64 = predict_contiguous_64(model, images, geometry)
    reference, split_binary, reference_binary = reference_and_binary(config, 42, split49)
    _, contiguous_binary, _ = reference_and_binary(config, 42, contiguous64)
    np.savez_compressed(output / 'known3074_batching_diagnostic.npz', ids=np.asarray(ids), split49=split49, contiguous64=contiguous64)
    return {
        'status': 'known3074_batching_diagnostic',
        'scope': 'only fixed manifest 3074 IDs; no 5890 IDs, labels, or predictions read',
        'seed': 42,
        'reference': config['selected']['42'],
        'warm_checkpoint': config['warm42'],
        'r01_split49_max_abs_delta': float(np.max(np.abs(split49 - reference))),
        'historical_contiguous64_max_abs_delta': float(np.max(np.abs(contiguous64 - reference))),
        'split49_vs_contiguous64_max_abs_delta': float(np.max(np.abs(split49 - contiguous64))),
        'r01_split49_binary_exact': bool(np.array_equal(split_binary, reference_binary)),
        'historical_contiguous64_binary_exact': bool(np.array_equal(contiguous_binary, reference_binary)),
        'gate_tolerance_unchanged': float(config['max_abs_tolerance']),
        'diagnostic_predictions': str(output / 'known3074_batching_diagnostic.npz'),
    }


def gate(config: dict, output: Path, models: Path) -> dict:
    ids, images, geometry, labels = load_known_3074(config)
    models.mkdir(parents=True, exist_ok=False)
    saved, rows = {}, []
    for seed in config['seeds']:
        model = train_exact_historical(seed, images, geometry, labels)
        probabilities = predict_contiguous_64(model, images, geometry)
        reference, binary, reference_binary = reference_and_binary(config, seed, probabilities)
        delta = float(np.max(np.abs(probabilities - reference)))
        if delta > config['max_abs_tolerance'] or not np.array_equal(binary, reference_binary):
            raise AssertionError(f'exact replay gate failed seed{seed}: raw_max_abs={delta}')
        checkpoint = models / f'selected_seed{seed}.pt'
        torch.save({'model': model.state_dict(), 'seed': seed, 'source': 'exact_screen_feature_ideas_loop',
                    'raw_probability_max_abs_delta': delta, 'binary_exact': True}, checkpoint)
        saved[f'probabilities_seed{seed}'] = probabilities
        rows.append({'seed': seed, 'raw_probability_max_abs_delta': delta, 'binary_exact': True,
                     'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint)})
    np.savez_compressed(output / 'replayed_selected_probabilities.npz', ids=np.asarray(ids), **saved)
    return {'status': 'gate_passed', 'rows': rows, 'unseen_inference_authorized': False,
            'gate_tolerance_unchanged': float(config['max_abs_tolerance'])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, models = Path(config['output']), Path(config['models'])
    if (output / 'results.json').exists() or models.exists():
        raise FileExistsError('fresh r02 output and model paths required')
    torch.set_num_threads(config['threads'])
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    if config['mode'] == 'diagnostic':
        result = diagnostic(config, output)
    elif config['mode'] == 'gate':
        result = gate(config, output, models)
    else:
        raise ValueError('mode must be diagnostic or gate')
    result.update({'mode': config['mode'], 'cpu_threads': config['threads'], 'interop_threads': 1,
                   'source_sha256': {key: sha256(value) for key, value in {
                       'config': args.config, 'runner': __file__, 'original_runner': config['original_runner'],
                       'manifest': config['manifest'], 'package': config['package'],
                       'cache_ids': str(Path(config['cache']) / 'train_ids.csv'), 'warm42': config['warm42'],
                       'selected42': config['selected']['42'], 'selected43': config['selected']['43'],
                   }.items()}})
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
