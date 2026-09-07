"""Train-only supervised compression versus PCA, selected on calibration only."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from src.pretrained_policy import require_open_weights
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry


def fit_projection(name, x, y, train_count, components=64):
    if not 1 < train_count <= len(x) or len(x) != len(y):
        raise ValueError('Invalid training count or label rows')
    if not 1 <= components <= min(train_count - 1, x.shape[1]):
        raise ValueError('Invalid component count')
    if name == 'pls':
        transform = PLSRegression(n_components=components, scale=False, max_iter=300, tol=1e-5)
        transform.fit(x[:train_count], y[:train_count])
    elif name == 'pca':
        transform = PCA(n_components=components, svd_solver='randomized', random_state=42)
        transform.fit(x[:train_count])
    else:
        raise ValueError('Unknown projection')
    return transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='data/siglip2_so400m384')
    parser.add_argument('--manifest', default='reports/feature_screen_v1/manifest.json')
    parser.add_argument('--output', default='reports/single19_cpu_pls_v1')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cache = Path(args.cache)
    require_open_weights(json.loads((cache / 'config.json').read_text())['backbone'])
    manifest = json.loads(Path(args.manifest).read_text())
    parts = [manifest['parts'][key]['ids'] for key in ('train', 'calibration', 'screen')]
    flat = sum(parts, [])
    if len(set(flat)) != len(flat):
        raise ValueError('Train/calibration/screen overlap')
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id')['fold']
    if not (folds.loc[parts[0]] == 2).all() or not (folds.loc[parts[1] + parts[2]] == 1).all():
        raise ValueError('Unexpected folds')
    ids = pd.read_csv(cache / 'train_ids.csv', dtype={'item_id': str}).item_id
    raw = np.load(cache / 'train.npy', mmap_mode='r')
    meta = json.loads((cache / 'train_complete.json').read_text())
    positions = pd.Index(ids).get_indexer(flat)
    if not ids.is_unique or (positions < 0).any() or meta['rows'] != len(ids) or list(raw.shape) != meta['shape']:
        raise ValueError('Cache incomplete or misaligned')
    n, c = len(parts[0]), len(parts[1])
    views = np.asarray(raw[positions], dtype=np.float32)
    image = np.concatenate([views.mean(1), views.max(1), views.std(1, ddof=1)], axis=1)
    del views
    frame, _, _ = assemble(Path('data/AIC_data'), 'train')
    frame = cleaned_geometry(frame).loc[flat]
    selected = json.loads(Path('models_stat_v1/selection.json').read_text())['columns']
    cleaner = FeatureCleaner().fit(frame.iloc[:n][selected])
    frame = cleaner.transform(frame)
    medians = frame.iloc[:n].median().fillna(0)
    geom = frame.fillna(medians).to_numpy(np.float32)
    scaler = StandardScaler().fit(np.concatenate([image[:n], geom[:n]], axis=1))
    x = np.clip(scaler.transform(np.concatenate([image, geom], axis=1)), -10, 10)
    del image, geom
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite features')
    y = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id').loc[flat, TARGET_COLUMNS].to_numpy(np.float64)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    records = []
    for name in ('pls', 'pca'):
        print('FIT', name, x.shape, time.monotonic() - started, flush=True)
        transform = fit_projection(name, x, y, n)
        z = transform.transform(x)
        zscale = StandardScaler().fit(z[:n])
        z = zscale.transform(z)
        candidates = []
        best = None
        for components in (16, 32, 64):
            for strength in (.1, 1., 10., 100.):
                model = Ridge(alpha=strength).fit(z[:n, :components], y[:n])
                cal_probs = model.predict(z[n:n+c, :components]).clip(0, 1)
                a, rule, thresholds, metric = optimize_quality_blend(y[n:n+c], cal_probs)
                candidates.append({'components': components, 'ridge_alpha': strength, 'calibration': metric})
                if best is None or metric['score'] > best[0]:
                    best = (metric['score'], model, components, strength, a, rule, thresholds)
        _, model, components, strength, a, rule, thresholds = best
        # Evaluate screen only after the complete parameter choice is frozen.
        probabilities = model.predict(z[n:, :components]).clip(0, 1)
        screen = competition_score(y[n+c:], enforce_quality_consistency(probabilities[c:], a, rule) >= thresholds)
        record = {'representation': name, 'components': components, 'ridge_alpha': strength,
                  'calibration_candidates': candidates, 'screen': screen, 'seconds': time.monotonic() - started}
        records.append(record)
        np.savez_compressed(out / f'{name}_predictions.npz', probabilities=probabilities,
                            thresholds=thresholds, alpha=a, rule=rule, ids=np.array(flat[n:]))
        joblib.dump(dict(scaler=scaler, cleaner=cleaner, medians=medians, transform=transform,
                         zscale=zscale, head=model, components=components, thresholds=thresholds,
                         alpha=a, rule=rule), out / f'{name}_model.joblib')
        report = {'cache': args.cache, 'weights': {'quality': 10, 'artefacts': 10}, 'runs': records,
                  'note': 'Each representation and head is one model. Every fit uses training only. Hyperparameters and thresholds use calibration only. Screen is reused development data, not independent validation. Ridge output clipped to [0,1].'}
        (out / 'results.json').write_text(json.dumps(report, indent=2))
        print('RESULT', name, screen, 'components', components, 'alpha', strength, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
