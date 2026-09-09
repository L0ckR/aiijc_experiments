"""Pinned canonical-v2 resource/full-screen features against an unmodified raw-v2 cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.canonical_stat_features import canonical_order, canonical_statistics
from src.stat_features_v2 import mesh_statistics_v2


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def one(task):
    item, mesh_path, mesh_sha, names, seed, audit, output, config_sha = task
    target = Path(output) / (item + '.npz')
    raw_bytes = Path(mesh_path).read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() != mesh_sha:
        raise ValueError('Mesh pin changed: ' + item)
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as mesh:
        vertices, faces = mesh['vertices'], mesh['faces']
    result = canonical_statistics(vertices, faces, seed=seed)
    if set(result) != set(names):
        raise ValueError('Changed feature schema: ' + item)
    row = np.asarray([result[n] for n in names], dtype='f8')
    if not np.isfinite(row).all():
        raise ValueError('Nonfinite feature row')
    extra = {}
    if audit:
        raw = mesh_statistics_v2(vertices, faces, seed=seed)
        extra['raw_features'] = np.asarray([raw[n] for n in names], dtype='f8')
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(vertices))
        inverse = np.empty(len(order), dtype=np.int64)
        inverse[order] = np.arange(len(order))
        other_faces = inverse[faces[rng.permutation(len(faces))]]
        a, b = canonical_order(vertices, faces), canonical_order(vertices[order], other_faces)
        if not np.array_equal(a[0], b[0]) or not np.array_equal(a[0][a[1]], b[0][b[1]]):
            raise AssertionError('Coordinate-order invariance failed: ' + item)
        repeated = canonical_statistics(vertices[order], other_faces, seed=seed)
        if not np.array_equal(row, np.asarray([repeated[n] for n in names])):
            raise AssertionError('Feature-order invariance failed: ' + item)
    tmp = target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, item_id=np.asarray(item), features=row, feature_names=np.asarray(names),
                        mesh_sha256=np.asarray(mesh_sha), config_sha256=np.asarray(config_sha), **extra)
    os.replace(tmp, target)
    return item, row, extra.get('raw_features'), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out, cache = Path(cfg['output']), Path(cfg['row_cache'])
    if cfg['seed'] != 42 or type(cfg['workers']) is not int or not 1 <= cfg['workers'] <= 4:
        raise ValueError('Fixed seed42 and one-to-four CPU workers required')
    required = {cfg[k] for k in ['manifest', 'raw_v2_cache', 'mesh_hash_table']}
    required.update(['scripts/extract_canonical_stat_screen.py', 'src/canonical_stat_features.py',
                     'src/stat_features_v2.py', 'src/stat_features.py'])
    if cfg['mode'] == 'full':
        required.update(cfg[k] for k in ['resource_result', 'resource_features'])
    if not required.issubset(cfg['input_sha256']):
        raise ValueError('Missing required input pins')
    if out.exists() or cache.exists():
        raise FileExistsError('Fresh experiment paths required; inspect existing process before restarting')
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Source pin changed: ' + path)
    config_sha = sha(args.config)
    manifest = json.loads(Path(cfg['manifest']).read_text())
    parts = [manifest['parts'][p]['ids'] for p in ['train', 'calibration', 'screen']]
    if list(map(len, parts)) != [1553, 500, 1021] or len(set(sum(parts, []))) != 3074:
        raise ValueError('Invalid split')
    all_ids = sum(parts, [])
    with np.load(cfg['raw_v2_cache'], allow_pickle=False) as baseline:
        names = baseline['feature_names'].astype(str).tolist()
        raw_features = baseline['features'].copy()
        if (baseline['item_id'].astype(str).tolist() != all_ids or raw_features.shape != (3074, 487)
                or len(set(names)) != 487 or not np.isfinite(raw_features).all()
                or int(baseline['seed']) != cfg['seed']
                or str(baseline['schema_version'].item()) != 'stat_global_area_v2'):
            raise ValueError('Invalid raw-v2 control cache')
    ids = all_ids[:16] if cfg['mode'] == 'resource' else all_ids
    if cfg['mode'] not in ['resource', 'full']:
        raise ValueError('Invalid extraction mode')
    mesh_table = pd.read_csv(cfg['mesh_hash_table'], dtype={'item_id': str}).set_index('item_id')
    if not mesh_table.index.is_unique or mesh_table.loc[ids, 'mesh_sha256'].isna().any():
        raise ValueError('Missing or duplicated mesh provenance')
    known = {}
    if cfg['mode'] == 'full':
        marker = json.loads(Path(cfg['resource_result']).read_text())
        if not marker.get('raw_known_exact') or not marker.get('canonical_permutation_exact') or marker['rows'] != 16:
            raise ValueError('Resource gate failed')
        with np.load(cfg['resource_features'], allow_pickle=False) as value:
            if value['item_id'].astype(str).tolist() != all_ids[:16] or value['feature_names'].astype(str).tolist() != names:
                raise ValueError('Resource schema mismatch')
            known = dict(zip(all_ids[:16], value['features']))
        for item in known:
            if sha(Path(cfg['mesh_root'])/(item+'.npz')) != mesh_table.at[item, 'mesh_sha256']:
                raise ValueError('Reused resource mesh changed: ' + item)
    out.mkdir(parents=True)
    cache.mkdir(parents=True)
    started = time.monotonic()
    lookup = {item: i for i, item in enumerate(all_ids)}
    rows, peak = dict(known), 0.
    tasks = [(i, str(Path(cfg['mesh_root'])/(i+'.npz')), mesh_table.at[i, 'mesh_sha256'], names,
              cfg['seed'], cfg['mode'] == 'resource', str(cache), config_sha) for i in ids if i not in known]
    try:
        with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
            iterator = iter(tasks)
            pending = {pool.submit(one, task) for task in [next(iterator, None) for _ in range(cfg['workers'] * 2)] if task}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    item, row, raw, rss = future.result()
                    if raw is not None and not np.array_equal(raw, raw_features[lookup[item]]):
                        raise AssertionError('Direct raw-v2 replay differs: ' + item)
                    rows[item] = row
                    peak = max(peak, rss)
                    next_task = next(iterator, None)
                    if next_task is not None:
                        pending.add(pool.submit(one, next_task))
                progress = {'status': 'running', 'pid': os.getpid(), 'done': len(rows), 'total': len(ids),
                            'seconds': time.monotonic()-started, 'peak_individual_worker_rss_mib': peak}
                atomic_json(out/'progress.json', progress)
                if len(rows) % 32 < len(done) or len(rows) == len(ids):
                    print(json.dumps(progress), flush=True)
    except Exception as error:
        atomic_json(out/'failure.json', {'status': 'failed', 'error': repr(error), 'rows': len(rows)})
        raise
    x = np.asarray([rows[i] for i in ids])
    if x.shape != (len(ids), 487) or not np.isfinite(x).all():
        raise ValueError('Output matrix contract')
    np.savez_compressed(out/'features.npz', item_id=np.asarray(ids), feature_names=np.asarray(names),
                        features=x, seed=np.asarray(cfg['seed']), schema_version=np.asarray('stat_canonical_v2'))
    result = {'status': 'completed', 'rows': len(ids), 'columns': 487, 'mode': cfg['mode'],
              'raw_known_exact': True, 'canonical_permutation_exact': True, 'audit_rows': 16,
              'resource_reused': len(known), 'labels_read': False, 'seconds': time.monotonic()-started,
              'peak_individual_worker_rss_mib': peak, 'config_sha256': config_sha,
              'features_sha256': sha(out/'features.npz'), 'input_sha256': cfg['input_sha256'],
              'limits': ['Permutation and raw replay checks are on resource16, not every full-screen row.',
                         'Only ordering changes; no legacy-copy branch and no face/vertex removal.']}
    atomic_json(out/'complete.json', result)
    atomic_json(out/'progress.json', result)


if __name__ == '__main__':
    main()
