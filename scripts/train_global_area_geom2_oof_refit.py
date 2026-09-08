#!/usr/bin/env python3
"""OOF-only global-area local-feature correction over the frozen geometry-v2 arm.

This producer trains only the global_geom2 candidate.  Its zero/geom2 controls
are the hash-pinned completed predictions from the preceding OOF producer.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index_of(source, wanted):
    result = pd.Index(np.asarray(source).astype(str)).get_indexer(np.asarray(wanted).astype(str))
    assert (result >= 0).all()
    return result


def normalize_block(raw: np.ndarray, fit: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(raw[fit], axis=0)
    median[~np.isfinite(median)] = 0
    filled = np.where(np.isfinite(raw), raw, median)
    mean = filled[fit].mean(0, dtype=np.float64)
    std = np.maximum(filled[fit].std(0, dtype=np.float64), 1e-6)
    return np.clip((filled - mean) / std, -10, 10).astype(np.float32), median, mean, std


def infer(model, visual, geometry):
    model.eval()
    with torch.inference_mode():
        out = [model(torch.from_numpy(visual[i:i + 64]), torch.from_numpy(geometry[i:i + 64])).sigmoid().numpy()
               for i in range(0, len(visual), 64)]
    return np.concatenate(out).astype(np.float32)


def train_candidate(visual, raw, geom2, y, fit, pred, seed, cfg, path, ids, held_fold):
    base, raw_median, raw_mean, raw_std = normalize_block(raw, fit)
    aux, geom2_median, geom2_mean, geom2_std = normalize_block(geom2, fit)
    geometry = np.column_stack([base, aux]).astype(np.float32)
    assert np.isfinite(geometry).all()
    torch.manual_seed(seed)
    model = FrozenViewHead(2304, geometry.shape[1], width=256)
    order = fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed)).numpy()]
    pos_weight = torch.from_numpy(np.sqrt((len(fit) - y[fit].sum(0)) / np.maximum(y[fit].sum(0), 1)).clip(.75, 6).astype(np.float32))
    loader = DataLoader(TensorDataset(torch.from_numpy(visual[order]), torch.from_numpy(geometry[order]), torch.from_numpy(y[order])),
                        batch_size=64, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
    losses = []
    for _ in range(6):
        model.train(); total = 0.0
        for image, meta, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(image, meta), label, pos_weight=pos_weight)
            assert torch.isfinite(loss)
            loss.backward(); optimizer.step()
            total += loss.detach().item() * len(label)
        scheduler.step(); losses.append(total / len(fit))
    prediction = infer(model, visual[pred], geometry[pred])
    torch.save({
        'model': model.state_dict(), 'raw_median': raw_median, 'raw_mean': raw_mean, 'raw_std': raw_std,
        'geom2_median': geom2_median, 'geom2_mean': geom2_mean, 'geom2_std': geom2_std,
        'arm': 'global_geom2', 'seed': int(seed), 'training_ids': ids[fit].tolist(), 'epochs': 6,
        'scheduler_t_max': 8, 'held_fold': int(held_fold), 'training_folds': [x for x in (0, 1, 2) if x != held_fold],
        'raw_columns': cfg['raw_columns'], 'checkpoint_source_sha256': cfg['checkpoint_source_sha256'],
        'global_local_columns': cfg['global_local_columns'], 'global_cache_sha256': cfg['input_sha256'][cfg['global_cache']],
    }, path)
    return prediction, {'training_rows': int(len(fit)), 'prediction_rows': int(len(pred)), 'losses': losses,
                        'checkpoint': str(path), 'checkpoint_sha256': sha(path), 'fold': int(held_fold),
                        'seed': int(seed), 'arm': 'global_geom2', 'raw_columns': cfg['raw_columns']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out, models = Path(cfg['output']), Path(cfg['models'])
    assert not (out / 'results.json').exists() and not models.exists()
    for path, expected in cfg['input_sha256'].items():
        assert sha(path) == expected, path
    torch.set_num_threads(4)

    train_ids = pd.read_csv(cfg['train_legacy'], dtype=str, usecols=['item_id']).item_id.to_numpy(str)
    test_ids = pd.read_csv(cfg['test_ids'], dtype=str).item_id.to_numpy(str)
    all_ids = np.r_[train_ids, test_ids]
    assert len(all_ids) == 9633 and len(set(all_ids)) == len(all_ids)
    old_cfg = json.loads(Path(cfg['base_config']).read_text())
    assert old_cfg['raw_columns'] == cfg['raw_columns']
    base = np.load(cfg['base_predictions'], allow_pickle=False)
    assert np.array_equal(base['item_id'].astype(str), train_ids)
    assert np.array_equal(base['test_item_id'].astype(str), test_ids)
    for seed in cfg['seeds']:
        key = f'geom2_oof_{seed}'
        assert base[key].shape == (8964, 11) and np.isfinite(base[key]).all()

    train_raw = pd.read_csv(cfg['train_legacy'], dtype={'item_id': str}).set_index('item_id')
    test_raw = pd.read_csv(cfg['test_legacy'], dtype={'item_id': str}).set_index('item_id')
    numeric = [name for name in train_raw.columns if name in test_raw and pd.api.types.is_numeric_dtype(train_raw[name]) and pd.api.types.is_numeric_dtype(test_raw[name])]
    assert numeric == cfg['raw_columns']
    raw = np.r_[train_raw.loc[train_ids, numeric].replace([np.inf, -np.inf], np.nan).to_numpy(np.float64),
                test_raw.loc[test_ids, numeric].replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)]

    global_cache = np.load(cfg['global_cache'], allow_pickle=False)
    gx = np.asarray(global_cache['features'][index_of(global_cache['item_id'], all_ids)], np.float64)
    names = global_cache['feature_names'].astype(str).tolist()
    copied = np.asarray(global_cache['unaffected_legacy_copy'][index_of(global_cache['item_id'], all_ids)], np.uint8)
    local = [name for name in numeric if name.startswith('local_')]
    assert local == cfg['global_local_columns'] and len(local) == 357
    local_idx = np.array([numeric.index(name) for name in local])
    cache_idx = np.array([names.index(name) for name in local])
    assert len(set(names)) == len(names) and np.isfinite(np.nan_to_num(gx)).all()
    # The cache itself copied legacy locals for unaffected rows; assert that invariant before replacement.
    unaffected = copied.astype(bool)
    assert unaffected.sum() == cfg['expected_unaffected_rows']
    assert np.allclose(gx[unaffected][:, cache_idx], raw[unaffected][:, local_idx], rtol=0, atol=0, equal_nan=True)
    raw[:, local_idx] = gx[:, cache_idx]

    geom = np.load(cfg['geometry_v2'], allow_pickle=False)
    geom2 = np.asarray(geom['features'][index_of(geom['item_id'], all_ids)], np.float32)
    assert geom2.shape == (9633, 26)
    visual_cache = Path(cfg['siglip_cache'])
    visual = np.concatenate([
        np.asarray(np.load(visual_cache / (split + '.npy'), mmap_mode='r')[index_of(pd.read_csv(visual_cache / (split + '_ids.csv'), dtype=str).item_id, wanted)], np.float32)
        for split, wanted in [('train', train_ids), ('test', test_ids)]
    ])
    assert visual.shape == (9633, 6, 2304)
    labels = pd.read_csv(cfg['labels'], dtype=str).set_index('item_id').loc[train_ids, TARGET_COLUMNS].to_numpy(np.float32)
    folds = pd.read_csv(cfg['folds'], dtype=str).set_index('item_id').loc[train_ids, 'fold'].to_numpy(np.int8)
    assert set(folds) == {0, 1, 2}

    out.mkdir(parents=True, exist_ok=True); models.mkdir()
    saved = {'item_id': train_ids, 'test_item_id': test_ids, 'fold': folds,
             'control_geom2_oof_42': base['geom2_oof_42'], 'control_geom2_oof_43': base['geom2_oof_43']}
    runs = []; started = time.monotonic()
    for fold in (0, 1, 2):
        fit, pred = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        for seed in cfg['seeds']:
            p, row = train_candidate(visual, raw, geom2, labels, fit, pred, seed, cfg,
                                     models / f'global_geom2_{fold}_seed{seed}.pt', train_ids, fold)
            key = f'global_geom2_oof_{seed}'
            saved.setdefault(key, np.full((8964, 11), np.nan, np.float32)); saved[key][pred] = p
            runs.append(row)
        (out / 'training_progress.json').write_text(json.dumps(runs, indent=2) + '\n')
    for seed in cfg['seeds']:
        assert np.isfinite(saved[f'global_geom2_oof_{seed}']).all()
    np.savez_compressed(out / 'predictions.npz', **saved)
    results = {'status': 'completed', 'rows': 8964, 'test_rows': 0, 'original_folds': [0, 1, 2], 'runs': runs,
               'seconds': time.monotonic() - started, 'source_sha256': {**cfg['input_sha256'], 'runner': sha(__file__), 'config': sha(args.config)},
               'predictions_sha256': sha(out / 'predictions.npz'),
               'controls': 'geom2 OOF predictions loaded from hash-pinned preceding producer; zero and geom2 controls were not retrained.',
               'limitations': ['OOF producer evidence only; evaluation/calibration is separate.']}
    (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')

if __name__ == '__main__':
    main()
