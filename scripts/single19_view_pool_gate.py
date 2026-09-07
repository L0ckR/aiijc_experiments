"""Fixed learned off-diagonal view covariance versus zero covariance CPU gate."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score
from src.single19_view_pool import ViewCovarianceHead
from src.frozen_view_head import metric_label_weights
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble, cleaned_geometry, FeatureCleaner
from src.metrics import optimize_quality_blend, enforce_quality_consistency, competition_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='reports/single19_view_pool')
    parser.add_argument('--manifest', default='reports/siglip_quality_rank_control/manifest.json')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    args = parser.parse_args()
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        raise ValueError('Distinct explicit seeds required')
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('Fresh output required')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cache = Path('data/siglip2_so400m384')
    source = json.loads(Path(args.manifest).read_text())
    ids = sum([source['parts'][p]['ids'] for p in ('train', 'calibration', 'screen')], [])
    if len(ids) != len(set(ids)):
        raise ValueError('Overlapping fixed split')
    counts = [len(source['parts'][p]['ids']) for p in ('train', 'calibration', 'screen')]
    tr, cal, screen = np.split(np.arange(len(ids)), np.cumsum(counts)[:2])
    cache_ids = pd.read_csv(cache / 'train_ids.csv', dtype={'item_id': str}).item_id
    positions = pd.Index(cache_ids).get_indexer(ids)
    meta = json.loads((cache / 'train_complete.json').read_text())
    raw = np.load(cache / 'train.npy', mmap_mode='r')
    if not cache_ids.is_unique or (positions < 0).any() or raw.shape != tuple(meta['shape']) or len(cache_ids) != meta['rows']:
        raise ValueError('Invalid cache coverage or shape')
    x = np.array(raw[positions], dtype=np.float32)
    if x.shape != (len(ids), 6, 2304) or not np.isfinite(x).all():
        raise ValueError('Unexpected SigLIP descriptors')
    root = Path('data/AIC_data')
    labels = pd.read_csv(root / 'train.csv', dtype={'item_id': str}).set_index('item_id')
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[ids, 'fold'].to_numpy()
    if not (np.all(folds[tr] == 2) and np.all(folds[cal] == 1) and np.all(folds[screen] == 1)):
        raise ValueError('Original fold separation violated')
    frame, _, _ = assemble(root, 'train')
    frame = cleaned_geometry(frame).loc[ids]
    cleaner = FeatureCleaner().fit(frame.iloc[tr])
    frame = cleaner.transform(frame)
    median = frame.iloc[tr].median().fillna(0)
    g = frame.fillna(median).to_numpy(np.float32)
    mean, std = g[tr].mean(0), g[tr].std(0).clip(1e-6)
    g = np.clip((g - mean) / std, -10, 10)
    selected = set(json.loads(Path('models_stat_v1/selection.json').read_text())['columns'])
    g *= np.array([c in selected for c in cleaner.columns], dtype=np.float32)
    positive = y[tr].sum(0)
    pw = torch.from_numpy(np.sqrt((len(tr) - positive) / np.maximum(positive, 1))).clamp(.75, 6)
    if counts != [1553,500,1021]:raise ValueError('Exact compact counts required')
    loss_weights=metric_label_weights(torch.from_numpy(y[tr]))
    out.mkdir(parents=True)
    manifest = {'parts': source['parts'], 'cache': str(cache), 'epochs': 8, 'batch_size': 64,
                'promotion_criterion': {'mean_score_delta_min':0.15,'positive_seeds_required':2,'quality_ap_delta_each_seed_min':0.0},
                'seeds': args.seeds, 'source_manifest': args.manifest, 'geometry_columns': cleaner.columns, 'metric_loss':True, 'rank':16,
                'note': 'Learned rank16 off-diagonal covariance vs same-parameter zero-covariance control; metric BCE; fixed final epoch; train-only preprocessing; calibration-only thresholds. Reused development screen, no fold0.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    results = []
    for seed in args.seeds:
        for variant in ('zero', 'covariance'):
            target = out / variant
            target.mkdir(exist_ok=True)
            (target / 'manifest.json').write_text(json.dumps(manifest, indent=2))
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = ViewCovarianceHead(x.shape[-1], g.shape[-1], zero_covariance=variant == 'zero')
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
            loader = DataLoader(TensorDataset(torch.from_numpy(x[tr]), torch.from_numpy(g[tr]), torch.from_numpy(y[tr])),
                                batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
            started = time.monotonic()
            losses = []
            for _ in range(8):
                model.train()
                running = []
                for xb, gb, yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(model(xb, gb), yb, pos_weight=pw,reduction='none')*loss_weights).sum(1).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    optimizer.step()
                    running.append(float(loss.detach()))
                scheduler.step()
                losses.append(float(np.mean(running)))
            model.eval()
            with torch.inference_mode():
                p = np.concatenate([model(torch.from_numpy(x[i:i+64]), torch.from_numpy(g[i:i+64])).sigmoid().numpy()
                                    for i in range(0, len(ids), 64)])
            alpha, rule, thresholds, _ = optimize_quality_blend(y[cal], p[cal])
            prediction = enforce_quality_consistency(p[screen], alpha, rule) >= thresholds
            row = {'seed': seed, 'variant': variant, 'metrics': competition_score(y[screen], prediction),
                   'quality_ap': float(average_precision_score(y[screen, -1], p[screen, -1])),
                   'artefacts_weighted_ap': float(average_precision_score(y[screen, :-1], p[screen, :-1], average='weighted')),
                   'seconds': time.monotonic() - started, 'training_loss': losses}
            np.savez_compressed(target / f'selected_{seed}.npz', probabilities=p, alpha=alpha, rule=rule,
                                thresholds=thresholds, ids=np.asarray(ids))
            torch.save({'model': model.state_dict(), 'zero_covariance': variant == 'zero', 'seed': seed,
                        'geometry_columns': cleaner.columns, 'median': median.to_numpy(), 'mean': mean, 'std': std,
                        'selected': sorted(selected), 'alpha': alpha, 'rule': rule, 'thresholds': thresholds}, target / f'head_{seed}.pt')
            results.append(row)
            (out / 'results.json').write_text(json.dumps({'runs': results}, indent=2))
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
