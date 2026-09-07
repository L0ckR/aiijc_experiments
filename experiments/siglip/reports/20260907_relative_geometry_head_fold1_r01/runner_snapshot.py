"""Single frozen SigLIP head: matched zero channels versus relative geometry."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.tabular_pipeline import assemble, cleaned_geometry, FeatureCleaner
from src.metrics import competition_score, optimize_quality_blend, enforce_quality_consistency


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluation_partition(ids, folds, held_fold):
    if not ids.is_unique or not folds.index.is_unique or set(ids) != set(folds.index):
        raise ValueError('Unique complete ID contract')
    values = folds.loc[ids, 'fold'].to_numpy()
    fit = np.flatnonzero(values != held_fold)
    held = np.flatnonzero(values == held_fold)
    if not len(fit) or not len(held):
        raise ValueError('Nonempty fit and held required')
    return values, fit, held


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out, models = Path(cfg['report']), Path(cfg['models'])
    if (out / 'results.json').exists() or models.exists():
        raise FileExistsError('Fresh run required')
    models.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    labels = pd.read_csv(cfg['labels'], dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv(cfg['folds'], dtype={'item_id': str}).set_index('item_id')
    ids = pd.read_csv(Path(cfg['cache']) / 'train_ids.csv', dtype={'item_id': str}).item_id
    assert ids.is_unique and set(ids) == set(labels.index) == set(folds.index)
    held_fold = cfg.get('evaluation_fold', 0)
    fold, fit, _ = evaluation_partition(ids, folds, held_fold)
    assert len(fit) == cfg.get('expected_fit_rows', 5961)
    baseline = np.load(cfg['baseline'], allow_pickle=False) if cfg.get('baseline') else None
    query_ids = baseline['item_id'].astype(str) if baseline is not None else labels.index[folds.loc[labels.index, 'fold'] == held_fold].to_numpy(str)
    query = pd.Index(ids).get_indexer(query_ids)
    assert len(query) == cfg.get('expected_held_rows', 3003)
    assert (query >= 0).all() and (fold[query] == held_fold).all() and not set(query) & set(fit)
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    if baseline is not None:
        assert np.array_equal(y[query], baseline['y'])
    relative = np.load(cfg['relative_features'], allow_pickle=False)
    assert set(relative['reference_ids']) == set(ids.iloc[fit])
    order = pd.Index(relative['item_id'].astype(str)).get_indexer(ids)
    assert (order >= 0).all() and len(set(order)) == len(ids)
    extra = relative['features'][order].astype(np.float32)
    neighbor_ids = relative['reference_ids'][relative['neighbor_indices'][order]]
    assert not (neighbor_ids == ids.to_numpy(str)[:, None]).any()
    assert not set(neighbor_ids.ravel()) & set(query_ids)
    assert np.isfinite(extra).all() and extra.shape == (8964, 108)
    geometry, _, _ = assemble(Path('data/AIC_data'), 'train')
    geometry = cleaned_geometry(geometry).loc[ids]
    selected = json.loads(Path(cfg['selection']).read_text())['columns']
    cleaner = FeatureCleaner().fit(geometry.iloc[fit][selected])
    geometry = cleaner.transform(geometry)
    median = geometry.iloc[fit].median().fillna(0)
    raw = geometry.fillna(median).to_numpy(np.float32)
    combined = np.column_stack([raw, extra])
    mean, std = combined[fit].mean(0), combined[fit].std(0).clip(1e-6)
    combined = np.clip((combined - mean) / std, -10, 10).astype(np.float32)
    image_cache = np.load(Path(cfg['cache']) / 'train.npy', mmap_mode='r')
    views = np.array(image_cache, dtype=np.float32)
    assert views.shape[:2] == (8964, 6) and np.isfinite(views).all()
    tx, ty = torch.from_numpy(views), torch.from_numpy(y)
    positive = ty[fit].sum(0)
    pos_weight = ((len(fit) - positive) / positive.clamp_min(1)).sqrt().clamp(.75, 6)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    split = np.load(cfg['splits'], allow_pickle=False)
    predictions = {'item_id': query_ids, 'y': y[query].astype(np.int8)}
    probabilities = {'item_id': query_ids}
    records, history, all_results = [], [], []
    for seed in cfg['seeds']:
        for variant in ['zero_relative_control', 'relative_geometry']:
            torch.manual_seed(seed)
            np.random.seed(seed)
            g = combined.copy()
            if variant == 'zero_relative_control':
                g[:, raw.shape[1]:] = 0
            tg = torch.from_numpy(g)
            model = FrozenViewHead(views.shape[-1], combined.shape[1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['epochs'])
            train = DataLoader(TensorDataset(tx[fit], tg[fit], ty[fit]), batch_size=64,
                shuffle=True, generator=torch.Generator().manual_seed(seed))
            for epoch in range(cfg['epochs']):
                model.train()
                loss_sum = 0.
                for x, geom, target in train:
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x, geom), target)
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    optimizer.step()
                    loss_sum += float(loss.detach())
                scheduler.step()
                row = dict(seed=seed, variant=variant, epoch=epoch+1, loss=loss_sum/len(train), seconds=time.monotonic()-start)
                history.append(row)
                (out / 'history.json').write_text(json.dumps(history, indent=2))
                print(json.dumps(row), flush=True)
            model.eval()
            with torch.inference_mode():
                p = np.concatenate([model(tx[ix], tg[ix]).sigmoid().numpy() for ix in np.array_split(query, 48)])
            key = f'{variant}_s{seed}'
            probabilities[key] = p
            pred = np.full_like(y[query], -1, dtype=np.int8)
            seen = np.zeros(len(query), int)
            for outer in range(3):
                cal, held = split[f'o{outer}_s{seed}_cal'], split[f'o{outer}_s{seed}_held']
                assert not set(cal) & set(held)
                alpha, rule, threshold, _ = optimize_quality_blend(y[query][cal], p[cal])
                pred[held] = enforce_quality_consistency(p[held], alpha, rule) >= threshold
                seen[held] += 1
                records.append(dict(seed=seed, variant=variant, outer=outer, alpha=alpha, rule=rule,
                    thresholds=threshold.tolist(), metrics=competition_score(y[query][held], pred[held])))
            assert (seen == 1).all() and np.isin(pred, [0, 1]).all()
            predictions[key] = pred
            torch.save({'model': model.state_dict(), 'train_ids': ids.iloc[fit].tolist(), 'seed': seed,
                'variant': variant, 'epochs': cfg['epochs'], 'raw_geometry_columns': cleaner.columns,
                'raw_median': median.to_numpy(), 'mean': mean, 'std': std,
                'relative_cache': cfg['relative_features'], 'zero_relative': variant == 'zero_relative_control'}, models / f'{key}.pt')
            all_results.append(dict(seed=seed, variant=variant, metrics=competition_score(y[query], pred),
                strong_baseline_metrics=competition_score(y[query], baseline[f'baseline_s{seed}']) if baseline is not None else None))
            print(json.dumps(all_results[-1]), flush=True)
            np.savez_compressed(out / 'predictions.npz', **predictions)
            np.savez_compressed(out / 'probabilities.npz', **probabilities)
    comparisons = []
    for seed in cfg['seeds']:
        target = y[query]
        a, b = predictions[f'zero_relative_control_s{seed}'], predictions[f'relative_geometry_s{seed}']
        delta = competition_score(target, b)['score'] - competition_score(target, a)['score']
        rng = np.random.default_rng(20260907)
        bootstrap = []
        for _ in range(500):
            ix = rng.integers(0, len(target), len(target))
            bootstrap.append(competition_score(target[ix], b[ix])['score'] - competition_score(target[ix], a[ix])['score'])
        comparisons.append(dict(seed=seed, delta=delta, conditional_bootstrap95=np.quantile(bootstrap, [.025, .975]).tolist()))
    files = [cfg[k] for k in ['labels', 'folds', 'selection', 'relative_features', 'baseline', 'splits'] if cfg.get(k)]
    files += [str(Path(cfg['cache']) / name) for name in ['train.npy', 'train_ids.csv', 'config.json']]
    result = {'runs': all_results, 'comparisons': comparisons, 'per_outer': records,
        'seconds': time.monotonic()-start, 'train_rows': len(fit), 'held_rows': len(query), 'evaluation_fold': held_fold,
        'feature_dimensions': {'raw': raw.shape[1], 'relative': extra.shape[1]}, 'source_sha256': {p: digest(p) for p in files},
        'script_sha256': digest(__file__), 'config_sha256': digest(args.config),
        'note': f'Single frozen-image/geometry model; fixed{cfg["epochs"]}epochs, no checkpoint selection. Same-width zero-channel control. Queryfold{held_fold} excluded from gradient fitting and all relative-geometry reference sets. Reused development/calibration, not independent LB evidence.'}
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(comparisons), flush=True)


if __name__ == '__main__':
    main()
