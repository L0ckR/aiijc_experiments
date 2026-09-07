"""Complete surface diagnostics with immutable-input, ID and resume checks."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fast_surface_boundary_features import features, feature_names


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calculate(path):
    with np.load(path, allow_pickle=False) as mesh:
        return np.r_[features(mesh['vertices'], mesh['faces']),
                     features(mesh['vertices'], mesh['faces'], welded=True)]


def write_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg['output'])
    if (out / 'complete.json').exists():
        raise FileExistsError('Already completed')
    for path, expected in cfg['input_sha256'].items():
        assert sha(path) == expected, path
    hashes = {**cfg['input_sha256'], 'runner': sha(__file__), 'config': sha(args.config)}
    known = np.load(cfg['known_cache'], allow_pickle=False)
    train_ids = np.load(cfg['geometry_all'], allow_pickle=False)['item_id'].astype(str)
    test_ids = pd.read_csv(cfg['test_csv'], usecols=['item_id'], dtype=str).item_id.to_numpy()
    ids = np.r_[train_ids, test_ids]
    known_ids = known['item_id'].astype(str)
    names = np.asarray(feature_names('raw_') + feature_names('welded_'))
    assert len(train_ids) == 8964 and len(test_ids) == 669 and len(set(ids)) == 9633
    assert len(known_ids) == len(set(known_ids)) == 3074 and set(known_ids) <= set(train_ids)
    assert known['features'].shape == (3074, 40) and np.isfinite(known['features']).all()
    assert np.array_equal(known['names'], names)
    paths = {p.stem: p for p in Path(cfg['train_root']).glob('*.npz')}
    test_paths = {p.stem: p for p in Path(cfg['test_root']).glob('*.npz')}
    assert set(paths) == set(train_ids) and set(test_paths) == set(test_ids)
    assert not set(paths) & set(test_paths)
    paths.update(test_paths)
    positions = {item: i for i, item in enumerate(ids)}
    known_pos = np.asarray([positions[item] for item in known_ids])
    id_hash = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        replay = np.asarray(list(pool.map(calculate, [paths[item] for item in known_ids[:16]])))
        assert np.array_equal(replay, known['features'][:16]), 'known16 recomputation mismatch'
        write_json(out / 'known16_replay.json', {'status': 'PASS', 'rows': 16, 'max_abs': 0.0})
        progress_path = out / 'progress.json'
        if progress_path.exists():
            previous = json.loads(progress_path.read_text())
            assert previous['hashes'] == hashes and previous['ids_sha256'] == id_hash
            x = np.load(out / 'features.npy', mmap_mode='r+')
            done = np.load(out / 'done.npy', mmap_mode='r+')
            assert x.shape == (9633, 40) and done.shape == (9633,)
            assert np.isin(done, [0, 1]).all() and np.isfinite(x[done.astype(bool)]).all()
        else:
            x = np.lib.format.open_memmap(out / 'features.npy', mode='w+', dtype=np.float32, shape=(9633, 40))
            x[:] = np.nan
            done = np.lib.format.open_memmap(out / 'done.npy', mode='w+', dtype=np.uint8, shape=(9633,))
            done[:] = 0
            x[known_pos] = known['features']
            done[known_pos] = 1
        assert np.array_equal(x[known_pos], known['features']) and done[known_pos].all()

        def checkpoint(status='running', **extra):
            x.flush()
            done.flush()
            record = {'status': status, 'done': int(done.sum()), 'hashes': hashes,
                      'ids_sha256': id_hash, 'seconds_this_invocation': time.monotonic() - started, **extra}
            write_json(progress_path, record)
            print(json.dumps({k: record[k] for k in ('status', 'done', 'seconds_this_invocation')}), flush=True)

        checkpoint()
        todo = [item for item in ids if not done[positions[item]]]
        futures = {pool.submit(calculate, paths[item]): item for item in todo}
        for count, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                row = future.result()
                assert row.shape == (40,) and np.isfinite(row).all()
            except Exception as error:
                checkpoint('failed', failure_id=item, error_type=type(error).__name__, error=str(error))
                for other in futures:
                    other.cancel()
                raise
            x[positions[item]] = row
            done[positions[item]] = 1
            if count % 32 == 0:
                checkpoint()
        assert done.all() and np.isfinite(x).all()
        assert np.array_equal(x[known_pos], known['features'])
        for path, expected in cfg['input_sha256'].items():
            assert sha(path) == expected, path
        np.savez_compressed(out / 'features_all.npz', item_id=ids, features=np.asarray(x), names=names,
                            known3074_mask=np.isin(ids, known_ids))
        result = {'status': 'PASS', 'rows': 9633, 'train_rows': 8964, 'test_rows': 669, 'columns': 40,
                  'labels_read': False, 'known16_recomputed_bit_exact': True, 'known3074_reused_bit_exact': True,
                  'seconds': time.monotonic() - started, 'hashes': hashes,
                  'features_sha256': sha(out / 'features_all.npz')}
        write_json(out / 'complete.json', result)
        checkpoint('completed')


if __name__ == '__main__':
    main()
