"""Expand the tested full-triangle measurements to the fixed 3074-row screen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.probe_full_triangle_distributions import one, sha


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True); args = parser.parse_args()
    cfg = json.loads(args.config.read_text()); out = Path(cfg['output'])
    if out.exists():
        raise FileExistsError('Fresh output required; inspect live processes before retrying')
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pin mismatch: ' + path)
    marker = json.loads(Path(cfg['resource_result']).read_text())
    if marker.get('status') != 'completed' or marker.get('rows') != 16 or marker.get('columns') != 127:
        raise ValueError('Failed resource gate')
    manifest = json.loads(Path(cfg['manifest']).read_text())
    parts = [manifest['parts'][p]['ids'] for p in ['train', 'calibration', 'screen']]
    ids = sum(parts, [])
    if list(map(len, parts)) != [1553, 500, 1021] or len(set(ids)) != 3074:
        raise ValueError('Split contract')
    with np.load(cfg['canonical_cache'], allow_pickle=False) as source:
        all_names = source['feature_names'].astype(str).tolist()
        if source['item_id'].astype(str).tolist() != ids or source['features'].shape != (3074, 487):
            raise ValueError('Canonical baseline schema')
        names = [n for n in all_names if n.startswith('tri_') and n not in ['tri_sampled', 'tri_invalid_faces', 'tri_nonfinite_vertices']]
        baseline = source['features'][:, [all_names.index(n) for n in names]]
    with np.load(cfg['resource_features'], allow_pickle=False) as resource:
        if (resource['item_id'].astype(str).tolist() != ids[:16] or resource['feature_names'].astype(str).tolist() != names
                or resource['features'].shape != (16, 127) or not np.isfinite(resource['features']).all()):
            raise ValueError('Resource schema')
        rows = resource['features'].tolist()
    table = pd.read_csv(cfg['mesh_hash_table'], dtype={'item_id': str}).set_index('item_id')
    if not table.index.is_unique or table.loc[ids, 'mesh_sha256'].isna().any():
        raise ValueError('Mesh hash table')
    for item in ids[:16]:
        if sha(Path(cfg['mesh_root'])/(item+'.npz')) != table.at[item, 'mesh_sha256']:
            raise ValueError('Resource mesh changed')
    tasks = [(i, str(Path(cfg['mesh_root'])/(i+'.npz')), table.at[i, 'mesh_sha256'], names) for i in ids[16:]]
    out.mkdir(parents=True); started = time.monotonic(); records = list(marker['records'])
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        for index, (item, row, faces, seconds, rss) in enumerate(pool.map(one, tasks, chunksize=1), 16):
            if faces <= 50000 and not np.array_equal(row, baseline[index]):
                raise AssertionError('Uncapped baseline mismatch: ' + item)
            rows.append(row); records.append({'item_id': item, 'faces': faces, 'seconds': seconds,
                                               'peak_worker_rss_mib': rss, 'max_abs_vs_capped': float(np.abs(row-baseline[index]).max()),
                                               'small_uncapped_exact': bool(np.array_equal(row, baseline[index])) if faces <= 50000 else None})
            if len(rows) % 32 == 0 or len(rows) == 3074:
                progress = {'status': 'running', 'done': len(rows), 'total': 3074, 'seconds': time.monotonic()-started}
                (out/'progress.json').write_text(json.dumps(progress, indent=2)+'\n');print(json.dumps(progress), flush=True)
    x = np.asarray(rows)
    if x.shape != (3074, 127) or not np.isfinite(x).all():
        raise ValueError('Full screen matrix')
    np.savez_compressed(out/'features.npz', item_id=np.asarray(ids), feature_names=np.asarray(names), features=x)
    result = {'status': 'completed', 'rows': 3074, 'columns': 127, 'labels_read': False, 'records': records,
              'seconds': time.monotonic()-started, 'resource_reused': 16, 'config_sha256': sha(args.config),
              'input_sha256': cfg['input_sha256'], 'features_sha256': sha(out/'features.npz')}
    (out/'complete.json').write_text(json.dumps(result, indent=2)+'\n');(out/'progress.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ['records','input_sha256']}, indent=2)+'\n')


if __name__ == '__main__':
    main()
