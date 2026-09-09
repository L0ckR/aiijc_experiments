"""Label-blind resource gate for uncapped nonlocal triangle distributions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.full_triangle_distributions import full_triangle_distributions


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def one(task):
    item, path, expected, names = task
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError('Mesh changed: ' + item)
    with np.load(io.BytesIO(content), allow_pickle=False) as mesh:
        v, f = mesh['vertices'], mesh['faces']
    start = time.monotonic()
    values = full_triangle_distributions(v, f)
    if set(values) != set(names):
        raise ValueError('Feature schema changed')
    return item, np.asarray([values[n] for n in names]), len(f), time.monotonic()-start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', type=Path, required=True); args = parser.parse_args()
    cfg = json.loads(args.config.read_text()); out = Path(cfg['output'])
    if out.exists():
        raise FileExistsError('Fresh resource path required')
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pin mismatch: ' + path)
    with np.load(cfg['canonical_cache'], allow_pickle=False) as source:
        ids = source['item_id'].astype(str).tolist()[:16]
        names_all = source['feature_names'].astype(str).tolist()
        names = [n for n in names_all if n.startswith('tri_') and n not in ['tri_sampled', 'tri_invalid_faces', 'tri_nonfinite_vertices']]
        baseline = source['features'][:16, [names_all.index(n) for n in names]]
    if len(names) != 127 or len(set(ids)) != 16:
        raise ValueError('Expected fixed16 and127 distribution fields')
    table = pd.read_csv(cfg['mesh_hash_table'], dtype={'item_id': str}).set_index('item_id')
    tasks = [(i, str(Path(cfg['mesh_root'])/(i+'.npz')), table.at[i, 'mesh_sha256'], names) for i in ids]
    out.mkdir(parents=True); start = time.monotonic(); records = []; rows = []
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        for index, (item, row, faces, seconds, rss) in enumerate(pool.map(one, tasks, chunksize=1)):
            difference = float(np.abs(row-baseline[index]).max())
            if faces <= 50000 and not np.array_equal(row, baseline[index]):
                raise AssertionError('Uncapped-small control must be bit-exact: ' + item)
            rows.append(row); records.append({'item_id': item, 'faces': faces, 'seconds': seconds, 'peak_worker_rss_mib': rss,
                                               'max_abs_vs_capped': difference, 'small_uncapped_exact': bool(np.array_equal(row, baseline[index])) if faces <= 50000 else None})
    np.savez_compressed(out/'features.npz', item_id=np.asarray(ids), feature_names=np.asarray(names), features=np.asarray(rows), baseline_canonical=baseline)
    result = {'status': 'completed', 'rows': 16, 'columns': 127, 'records': records, 'seconds': time.monotonic()-start,
              'labels_read': False, 'config_sha256': sha(args.config), 'input_sha256': cfg['input_sha256'],
              'features_sha256': sha(out/'features.npz'), 'limitations': ['No classifier fit or score.',
                 'Only127 triangle measurements replaced; three legacy indicators and357 local descriptors remain outside this resource contrast.']}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
