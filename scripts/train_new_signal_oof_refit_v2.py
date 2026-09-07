"""Fixed OOF/full refits with canonical Unicode IDs; legacy inputs hash-pinned."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indexer(source_ids, requested_ids):
    source_ids = np.asarray(source_ids).astype(str)
    requested_ids = np.asarray(requested_ids).astype(str)
    assert len(source_ids) == len(set(source_ids))
    assert len(requested_ids) == len(set(requested_ids))
    positions = pd.Index(source_ids).get_indexer(requested_ids)
    assert (positions >= 0).all(), 'missing feature IDs'
    return positions


def infer(model, views, geometry, batch_size=64):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(views[start:start+batch_size]),
                                     torch.from_numpy(geometry[start:start+batch_size])).sigmoid().numpy()
                               for start in range(0, len(views), batch_size)])


def train_surface(views, geometry, surface, labels, fit, predict, seed, arm, cfg, checkpoint, train_ids):
    # Each fold gets a train-only scaler and the same initialization for zero/surface.
    mean = surface[fit].mean(0, dtype=np.float64)
    std = np.maximum(surface[fit].std(0, dtype=np.float64), 1e-6)
    aux = np.clip((surface - mean) / std, -10, 10).astype(np.float32)
    if arm == 'zero':
        aux[:] = 0
    combined = np.column_stack([geometry, aux]).astype(np.float32)
    torch.manual_seed(seed)
    model = FrozenViewHead(2304, 806, width=256)
    torch.manual_seed(seed)  # Same dropout sequence as the matched screen.
    order = fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed)).numpy()]
    positive = labels[fit].sum(0)
    pw = torch.from_numpy(np.sqrt((len(fit)-positive)/np.maximum(positive, 1)).clip(.75, 6).astype(np.float32))
    loader = DataLoader(TensorDataset(torch.from_numpy(views[order]), torch.from_numpy(combined[order]),
                                     torch.from_numpy(labels[order])), batch_size=64, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
    losses = []
    for epoch in range(6):
        model.train()
        total = 0.
        for batch_views, batch_geometry, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(batch_views, batch_geometry), targets, pos_weight=pw)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(targets)
        scheduler.step()
        losses.append(total/len(fit))
    p = infer(model, views[predict], combined[predict])
    assert p.shape == (len(predict), 11) and np.isfinite(p).all()
    torch.save({'model': model.state_dict(), 'surface_mean': mean, 'surface_std': std, 'arm': arm,
                'seed': seed, 'training_ids': np.asarray(train_ids)[fit].tolist(),
                'epochs': 6, 'scheduler_t_max': 8, 'config': cfg}, checkpoint)
    return p, {'training_rows': len(fit), 'prediction_rows': len(predict), 'seed': seed,
               'arm': arm, 'training_losses': losses, 'checkpoint': str(checkpoint),
               'checkpoint_sha256': sha(checkpoint)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    mode = cfg['mode']
    assert mode in ['base', 'surface']
    out, models = Path(cfg['output']), Path(cfg['models'])
    assert not (out/'results.json').exists() and not models.exists(), 'fresh training output required'
    for path, expected in cfg['input_sha256'].items():
        assert sha(path) == expected, path
    torch.set_num_threads(4)
    assert cfg['epochs'] == 6 and cfg['scheduler_t_max'] == 8 and cfg['seeds'] == [42, 43]
    train_geometry = np.load(cfg['train_geometry'], allow_pickle=False)
    ids = train_geometry['item_id'].astype(str)
    test_ids = pd.read_csv(cfg['test_ids'], usecols=['item_id'], dtype=str).item_id.to_numpy(dtype=str)
    assert len(ids) == 8964 and len(test_ids) == 669 and len(set(np.r_[ids, test_ids])) == 9633
    all_ids = np.r_[ids, test_ids]
    test_geometry = np.load(cfg['test_geometry'], allow_pickle=False)
    g = np.r_[train_geometry['g'], test_geometry['g'][indexer(test_geometry['item_id'], test_ids)]].astype(np.float32)
    if mode == 'surface':
        # Locally generated legacy producer has an object string-ID array.
        # Its exact artifact hash is checked above; numerical arrays stay unchanged.
        s = np.load(cfg['surface'], allow_pickle=True)
        assert all(isinstance(item, str) for item in s['item_id'])
        surface = np.asarray(s['features'][indexer(s['item_id'], all_ids)], np.float32)
    else:
        surface = np.zeros((9633, 40), np.float32)
    cache = Path(cfg['siglip_cache'])
    parts = []
    for split, wanted in [('train', ids), ('test', test_ids)]:
        cache_ids = pd.read_csv(cache/(split+'_ids.csv'), dtype=str).item_id.to_numpy(dtype=str)
        raw = np.load(cache/(split+'.npy'), mmap_mode='r')
        parts.append(np.asarray(raw[indexer(cache_ids, wanted)], np.float32))
    views = np.concatenate(parts)
    assert views.shape == (9633, 6, 2304) and g.shape == (9633, 766) and surface.shape == (9633, 40)
    assert all(np.isfinite(x).all() for x in [views, g, surface])
    paqa_parts = []
    for path, wanted in [(cfg['paqa_train'], ids), (cfg['paqa_test'], test_ids)]:
        z = np.load(path, allow_pickle=False)
        paqa_parts.append(np.column_stack([z['embedding'], z['scores']])[indexer(z['item_id'], wanted)])
    px = np.concatenate(paqa_parts).astype(np.float32)
    assert px.shape == (9633, 518) and np.isfinite(px).all()
    # Replay historical fitted heads before training anything new.
    known = np.load(cfg['surface_known_predictions'], allow_pickle=False)
    ki = indexer(all_ids, known['ids'])
    scaler = np.load(cfg['surface_known_scaler'], allow_pickle=False)
    aux = np.clip((surface[ki]-scaler['mean'])/scaler['std'], -10, 10).astype(np.float32)
    replay = {}
    for seed in cfg['seeds']:
        for arm, historical in ([('zero', 'zero40')] if mode == 'base' else [('zero', 'zero40'), ('surface', 'surface40')]):
            model = FrozenViewHead(2304, 806, width=256)
            ck = Path(cfg['surface_known_models'])/f'{historical}_seed{seed}.pt'
            model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['model'])
            gg = np.column_stack([g[ki], np.zeros_like(aux) if arm == 'zero' else aux]).astype(np.float32)
            model.eval()
            with torch.inference_mode():
                pred = np.concatenate([model(torch.from_numpy(views[ki[ix]]), torch.from_numpy(gg[ix])).sigmoid().numpy()
                                       for ix in np.array_split(np.arange(len(ki)), 25)])
            delta = float(np.abs(pred-known[f'{historical}_p_{seed}']).max())
            assert delta <= 1e-6, (arm, seed, delta)
            replay[f'{arm}_{seed}'] = delta
    ph = joblib.load(cfg['paqa_known_head'])
    pr = np.load(cfg['paqa_known_predictions'], allow_pickle=False)
    pp = indexer(all_ids, pr['item_id'])
    pknown = np.column_stack([m.predict_proba(ph['scaler'].transform(px[pp]))[:, 1] for m in ph['models']]).astype(np.float32)
    replay['paqa_max_abs'] = float(np.abs(pknown-pr['probabilities']).max())
    assert replay['paqa_max_abs'] <= 1e-6
    out.mkdir(parents=True, exist_ok=True)
    (out/'known_head_replay.json').write_text(json.dumps(replay, indent=2)+'\n')
    # Labels are used only after feature alignment and all historical replay gates pass.
    frame = pd.read_csv(cfg['labels'], dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv(cfg['folds'], dtype={'item_id': str}).set_index('item_id')
    assert frame.index.is_unique and folds.index.is_unique and set(frame.index) == set(ids) == set(folds.index)
    y = frame.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    fold = folds.loc[ids, 'fold'].to_numpy(np.int8)
    assert np.isin(y, [0, 1]).all() and set(fold) == {0, 1, 2}
    models.mkdir(parents=True)
    if mode == 'surface':
        # Hash-pinned, independently audited local base artifact; its test IDs
        # were serialized as Python strings. Canonicalize only this metadata.
        inherited = np.load(cfg['base_predictions'], allow_pickle=True)
        saved = {key: inherited[key] for key in inherited.files}
        assert all(isinstance(item, str) for item in saved['test_item_id'])
        saved['test_item_id'] = saved['test_item_id'].astype(str)
        assert np.array_equal(saved['item_id'], ids) and np.array_equal(saved['test_item_id'], test_ids)
        assert np.array_equal(saved['fold'], fold)
        base_result = json.loads(Path(cfg['base_results']).read_text())
        assert base_result['full_refit'] and base_result['mode'] == 'base'
        assert sha(cfg['base_predictions']) == base_result['predictions_sha256']
    else:
        saved = {'item_id': ids, 'fold': fold, 'test_item_id': test_ids}
    trained_arms = ['zero'] if mode == 'base' else ['surface']
    for arm in trained_arms:
        for seed in cfg['seeds']:
            saved[f'{arm}_oof_{seed}'] = np.full((8964, 11), np.nan, np.float32)
    if mode == 'base':
        saved['paqa_oof'] = np.full((8964, 11), np.nan, np.float32)
    runs = [] if mode == 'base' else list(base_result['runs'])
    started = time.monotonic()
    for outer in [0, 1, 2, 'full']:
        fit = np.arange(8964) if outer == 'full' else np.flatnonzero(fold != outer)
        valid = np.arange(8964, 9633) if outer == 'full' else np.flatnonzero(fold == outer)
        assert outer == 'full' or not set(fit) & set(valid)
        if mode == 'base':
            scaler = StandardScaler().fit(px[fit])
            transformed_fit, transformed_valid = scaler.transform(px[fit]), scaler.transform(px[valid])
            regressors = []
            probs = []
            for j in range(11):
                lr = LogisticRegression(C=.1, class_weight='balanced', solver='liblinear', max_iter=1000, random_state=42)
                lr.fit(transformed_fit, y[fit, j])
                regressors.append(lr)
                probs.append(lr.predict_proba(transformed_valid)[:, 1])
            prob = np.column_stack(probs).astype(np.float32)
            if outer == 'full': saved['paqa_test'] = prob
            else: saved['paqa_oof'][valid] = prob
            path = models/f'paqa_{outer}.joblib'
            joblib.dump({'scaler': scaler, 'models': regressors, 'columns': TARGET_COLUMNS,
                         'training_ids': ids[fit], 'feature_order': 'embedding512_then_scores6'}, path)
            runs.append({'fold': outer, 'arm': 'paqa', 'training_rows': len(fit), 'prediction_rows': len(valid),
                         'checkpoint': str(path), 'checkpoint_sha256': sha(path)})
        for seed in cfg['seeds']:
            for arm in trained_arms:
                path = models/f'{arm}_{outer}_seed{seed}.pt'
                prob, record = train_surface(views, g, surface, y, fit, valid, seed, arm, cfg, path, ids)
                record['fold'] = outer
                runs.append(record)
                if outer == 'full': saved[f'{arm}_test_{seed}'] = prob
                else: saved[f'{arm}_oof_{seed}'][valid] = prob
                print(json.dumps({'fold': outer, 'arm': arm, 'seed': seed, 'rows': len(fit), 'seconds': time.monotonic()-started}), flush=True)
        (out/'training_progress.json').write_text(json.dumps(runs, indent=2)+'\n')
    for key, value in saved.items():
        if '_oof' in key or '_test_' in key or key == 'paqa_test':
            assert np.isfinite(value).all() and ((value >= 0) & (value <= 1)).all(), key
    for path, expected in cfg['input_sha256'].items():
        assert sha(path) == expected, path
    np.savez_compressed(out/'predictions.npz', **saved)
    result = {'status': 'completed', 'mode': mode, 'rows': 8964, 'test_rows': 669, 'full_refit': True,
              'original_folds': [0, 1, 2], 'epochs': 6, 'scheduler_t_max': 8, 'runs': runs,
              'seconds': time.monotonic()-started, 'known_replay': replay,
              'versions': {'numpy': np.__version__, 'torch': torch.__version__, 'sklearn': sklearn.__version__},
              'source_sha256': {**cfg['input_sha256'], 'runner': sha(__file__), 'config': sha(args.config)},
              'predictions_sha256': sha(out/'predictions.npz'),
              'limitations': ['Original folds and fixed recipe were previously used in development.',
                              'Geometry766 uses the preserved historical transform; surface/PAQA scaling fits each training split.',
                              'No model or epoch selected on this run OOF labels; calibration/ensemble evaluation is separate.']}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
