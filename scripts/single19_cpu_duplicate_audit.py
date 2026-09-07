"""Exact decoded-image/input collision audit; no learned prediction or GPU use."""
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
from src.config import TARGET_COLUMNS
from src.paths import build_file_index, resolve_split_dir


def grouped_f1_ceiling(labels, groups):
    """Exact optimum over deterministic per-label predictions constant per group."""
    groups = np.asarray(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    values = []
    for column in np.asarray(labels).T:
        positives = np.bincount(inverse, weights=column)
        total = positives.sum()
        if total == 0:
            values.append(0.)
            continue
        order = np.argsort(-positives / sizes, kind='stable')
        scores = 2 * np.cumsum(positives[order]) / (total + np.cumsum(sizes[order]))
        values.append(float(scores.max()))
    support = np.asarray(labels).sum(0)
    artifact = float(np.average(values[:-1], weights=support[:-1]))
    return {'per_label_f1': dict(zip(TARGET_COLUMNS, values)), 'quality_f1': values[-1],
            'artefacts_f1': artifact, 'score': 10 * (values[-1] + artifact)}


def collision_report(ids, hashes, y, folds):
    buckets = {}
    for i, digest in enumerate(hashes):
        buckets.setdefault(digest, []).append(i)
    collisions = []
    for digest, rows in buckets.items():
        if len(rows) < 2:
            continue
        changed = np.flatnonzero(y[rows].min(0) != y[rows].max(0))
        collisions.append({'sha256': digest, 'ids': [str(ids[i]) for i in rows],
                           'folds': folds[rows].tolist(), 'conflicting_labels': [TARGET_COLUMNS[i] for i in changed]})
    return {'unique_inputs': len(buckets), 'duplicate_groups': len(collisions),
            'duplicate_rows': sum(len(row['ids']) for row in collisions),
            'conflicting_groups': sum(bool(row['conflicting_labels']) for row in collisions),
            'cross_fold_groups': sum(len(set(row['folds'])) > 1 for row in collisions), 'groups': collisions,
            'deterministic_group_ceiling': grouped_f1_ceiling(y, hashes)}


def main():
    out = Path('reports/single19_cpu_duplicate_audit')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    ids = labels.index.to_numpy(str)
    y = labels[TARGET_COLUMNS].to_numpy(np.int8)
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[ids, 'fold'].to_numpy()
    manifest_path = Path('outputs/full_refit/siglip/png_ranges.json')
    ranges = json.loads(manifest_path.read_text())
    if len({r['id'] for r in ranges}) != len(ranges):
        raise ValueError('Duplicate manifest IDs')
    expected = {r['id']: r['sha256'] for r in ranges}
    file_hashes = [expected[i] for i in ids]
    original = pd.read_csv('data/AIC_data/train_stat_v1.csv', usecols=['item_id', 'image_sha256'], dtype=str).set_index('item_id')
    if original.loc[ids, 'image_sha256'].tolist() != file_hashes:
        raise ValueError('Independent original file-hash manifests disagree')
    index = build_file_index(resolve_split_dir(Path('data/AIC_data'), 'train'), '.png')
    def decoded(item):
        raw = index[item].read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[item]:
            raise ValueError('Current PNG disagrees with immutable manifest')
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert('RGB')
            h = hashlib.sha256()
            h.update(np.asarray(rgb.size, dtype='<i8').tobytes())
            h.update(rgb.tobytes())
        return h.hexdigest()
    pixels = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, digest in enumerate(pool.map(decoded, ids), 1):
            pixels.append(digest)
            if i % 1000 == 0:
                print('DECODED', i, len(ids), time.monotonic() - started, flush=True)
    cache = Path('data/siglip2_so400m384')
    cache_ids = pd.read_csv(cache / 'train_ids.csv', dtype={'item_id': str}).item_id
    views = np.load(cache / 'train.npy', mmap_mode='r')
    completed = json.loads((cache / 'train_complete.json').read_text())
    positions = pd.Index(cache_ids).get_indexer(ids)
    if not cache_ids.is_unique or (positions < 0).any() or list(views.shape) != completed['shape']:
        raise ValueError('Frozen cache incomplete or misaligned')
    feature_hashes = []
    for position in positions:
        row = np.asarray(views[position], dtype='<f4').copy()
        if not np.isfinite(row).all():
            raise ValueError('Nonfinite frozen features')
        row[row == 0] = 0  # Canonicalize signed zeros: numerically equal model inputs.
        feature_hashes.append(hashlib.sha256(row.tobytes()).hexdigest())
    hashes = {'png_file': file_hashes, 'decoded_rgb': pixels, 'frozen_siglip_descriptor': feature_hashes}
    reports = {name: collision_report(ids, values, y, folds) for name, values in hashes.items()}
    # Image differences alone imply different complete inputs. Only compute
    # geometry when it can disambiguate actual image/descriptor collisions.
    if any(reports[name]['duplicate_groups'] for name in ('decoded_rgb', 'frozen_siglip_descriptor')):
        import torch
        from src.tabular_pipeline import assemble, cleaned_geometry
        saved = torch.load('models_siglip2_so400m_bce/fold_0.pt', map_location='cpu', weights_only=False)
        frame = cleaned_geometry(assemble(Path('data/AIC_data'), 'train')[0]).loc[ids, saved['stat_columns']]
        geometry = frame.replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
        geometry = np.where(np.isnan(geometry), saved['stat_median'], geometry).astype(np.float32)
        geometry = np.clip((geometry - saved['stat_mean']) / saved['stat_std'], -10, 10).astype('<f4')
        geometry[geometry == 0] = 0
        if not np.isfinite(geometry).all():
            raise ValueError('Nonfinite geometry')
        geom_hash = [hashlib.sha256(row.tobytes()).hexdigest() for row in geometry]
    else:
        geom_hash = None
    for name in ('decoded_rgb', 'frozen_siglip_descriptor'):
        combined = [a + b for a, b in zip(hashes[name], geom_hash)] if geom_hash is not None else hashes[name]
        reports[name + '_plus_geometry'] = collision_report(ids, combined, y, folds)
        reports[name + '_plus_geometry']['geometry_computed'] = geom_hash is not None
        reports[name + '_plus_geometry']['note'] = ('Exact saved fold0 standardized408-column geometry.' if geom_hash is not None else
            'No image/descriptor collision exists, so adding geometry cannot create a complete-input collision; geometry evaluation unnecessary.')
    pd.DataFrame({'item_id': ids, 'fold': folds, **hashes}).to_csv(out / 'input_hashes.csv', index=False)
    result = {'rows': len(ids), 'reports': reports, 'seconds': time.monotonic() - started,
              'threads': 2, 'original_manifest': str(manifest_path),
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'prior_audit': 'models_stat_v1/data_audit.json',
              'note': 'This is an oracle ceiling imposed only by exact input collisions, not an achievable test/LB prediction or estimate of irreducible label noise. No thresholds, models, labels, folds, or source features were modified. Image-only collisions never imply full-input impossibility when geometry differs.'}
    (out / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({name: {k: value[k] for k in ('unique_inputs', 'duplicate_groups', 'conflicting_groups')} for name, value in reports.items()}), flush=True)


if __name__ == '__main__':
    main()
