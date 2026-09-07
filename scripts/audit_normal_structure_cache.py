"""Independent completed-cache audit; --chunks-only never emits a final PASS."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

DIAGNOSTIC_IDS = [
    'c9ccc90f-8e8c-48af-bd62-9c1ca1252694',
    '688d3a6e-0303-4a05-b31c-117be42493cf',
    '87b47435-435a-4dd6-800f-3d2738820024',
    '9b8cdcb3-4f44-4d83-a8ea-b674e8e5870c',
]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'Hash mismatch: {path}')
    return actual


def completed_result(out):
    path = Path(out) / 'results.json'
    if not path.is_file():
        raise ValueError('Cache incomplete: results.json missing; no final audit permitted')
    result = json.loads(path.read_text())
    if result.get('status') != 'complete' or result.get('rows') != 8964 or result.get('shape') != [8964, 66]:
        raise ValueError('Completion contract failed')
    return result


def validate_arrays(ids, features, names, expected_ids, expected_names):
    if not np.array_equal(ids, expected_ids) or len(set(ids)) != len(ids):
        raise ValueError('Exact unique ordered ID contract failed')
    if not np.array_equal(names, expected_names) or len(set(names)) != 66:
        raise ValueError('Exact 66-name schema contract failed')
    if features.shape != (len(ids), 66) or not np.isfinite(features).all():
        raise ValueError('Finite feature shape contract failed')


def inspect_chunks(paths, ids, names, image_dir, full_matrix=None):
    seen = {}
    chunk_hashes = {}
    for path in paths:
        chunk_hashes[str(path)] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            index = archive['index']
            if index.ndim != 1 or index.dtype.kind not in 'iu' or not np.isin(index, np.arange(len(ids))).all():
                raise ValueError('Invalid chunk index')
            validate_arrays(archive['item_id'], archive['features'], archive['feature_names'], ids[index], names)
            image_hashes = archive['image_sha256']
            if image_hashes.shape != index.shape:
                raise ValueError('Chunk image-hash shape mismatch')
            if full_matrix is not None and not np.array_equal(archive['features'], full_matrix[index]):
                raise ValueError('Chunk values differ from completed cache')
            for i, expected in zip(index, image_hashes):
                i = int(i)
                if i in seen:
                    raise ValueError('Duplicate chunk row')
                seen[i] = require_hash(image_dir / f'{ids[i]}.png', str(expected))
    return seen, chunk_hashes


def atomic_json(path, payload):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--chunks-only', action='store_true', help='Snapshot audit of committed chunks; never final PASS')
    args = parser.parse_args()
    started = time.monotonic()
    config_path = Path(args.config)
    cfg = json.loads(config_path.read_text())
    out = Path(cfg['output'])
    result = None if args.chunks_only else completed_result(out)
    source = Path(cfg['feature_source'])
    schema_path = Path(cfg['schema_source'])
    require_hash(source, cfg['feature_source_sha256'])
    require_hash(schema_path, cfg['schema_source_sha256'])
    schema = json.loads(schema_path.read_text())
    names = np.array([f'normal_s{scale}_{name}_{aggregate}'
                      for scale in schema['fixed_scales_pixels']
                      for name in schema['per_view_per_scale']
                      for aggregate in schema['view_aggregations']], dtype=str)
    ids = pd.read_csv(cfg['id_csv'], usecols=['item_id'], dtype={'item_id': str}).item_id.to_numpy(str)
    if len(ids) != 8964 or len(set(ids)) != 8964 or len(names) != 66:
        raise ValueError('Expected complete dataset/schema')
    paths = sorted((out / 'chunks').glob('chunk_*.npz'))
    matrix = None
    if result is not None:
        require_hash(out / 'features.npz', result['features_sha256'])
        with np.load(out / 'features.npz', allow_pickle=False) as data:
            matrix = data['features'].copy()
            validate_arrays(data['item_id'], matrix, data['feature_names'], ids, names)
        if result['feature_names'] != names.tolist() or result['chunk_count'] != len(paths):
            raise ValueError('Result schema/chunk count mismatch')
        for path, expected in result['source_sha256'].items():
            if path != 'ordered_8964_png_manifest':
                require_hash(path, expected)
    seen, chunk_hashes = inspect_chunks(paths, ids, names, Path(cfg['image_directory']), matrix)
    if args.chunks_only:
        payload = {'status': 'PARTIAL_ONLY', 'final_pass': False, 'snapshot_chunk_count': len(paths),
                   'verified_rows': len(seen), 'png_hashes_verified': len(seen), 'source_pins_match': True,
                   'chunk_sha256': chunk_hashes, 'seconds': time.monotonic()-started,
                   'note': 'No completion claim; extraction may have committed more chunks after snapshot.'}
        atomic_json(out / 'partial_independent_audit.json', payload)
        print(json.dumps({k: v for k, v in payload.items() if k != 'chunk_sha256'}, indent=2))
        return
    if set(seen) != set(range(8964)):
        raise ValueError('Chunks do not cover each of 8964 rows exactly once')
    ordered_hash = hashlib.sha256('\n'.join(f'{ids[i]}:{seen[i]}' for i in range(len(ids))).encode()).hexdigest()
    if ordered_hash != result['source_sha256']['ordered_8964_png_manifest']:
        raise ValueError('Ordered PNG hash chain mismatch')
    # Fixed four diagnostic cases plus 16 deterministic ID-hash-ranked objects, independent of labels/features.
    if not set(DIAGNOSTIC_IDS).issubset(set(ids)):
        raise ValueError('Diagnostic case IDs missing')
    rest = sorted(set(ids)-set(DIAGNOSTIC_IDS), key=lambda item: hashlib.sha256(('normal-cache-audit-20260907:'+item).encode()).hexdigest())
    selected = DIAGNOSTIC_IDS + rest[:16]
    sys.path.insert(0, str(Path.cwd()))
    spec = importlib.util.spec_from_file_location('pinned_normal_feature_source', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = []
    for item in selected:
        image = Path(cfg['image_directory']) / f'{item}.png'
        values = module.object_features(image)
        if list(values) != names.tolist():
            raise ValueError('Recomputed names differ')
        first = np.array(list(values.values()), dtype=np.float64)
        second = np.array(list(module.object_features(image).values()), dtype=np.float64)
        index = int(np.flatnonzero(ids == item)[0])
        if not np.array_equal(first, second) or not np.array_equal(first, matrix[index]):
            raise ValueError(f'Recompute/determinism mismatch: {item}')
        rows.append({'item_id': item, 'index': index, 'image_sha256': seen[index], 'max_abs_error': 0.0, 'repeat_exact': True})
    require_hash(source, cfg['feature_source_sha256'])
    require_hash(out / 'features.npz', result['features_sha256'])
    payload = {'status': 'PASS', 'features_sha256': result['features_sha256'], 'rows': 8964, 'columns': 66,
               'source_hashes_verified': True, 'ordered_png_manifest_sha256': ordered_hash,
               'chunk_coverage_exact': True, 'chunk_values_match_full_exact': True, 'chunk_sha256': chunk_hashes,
               'all_png_hashes_verified': 8964, 'deterministic_recomputed_png_count': 20, 'recomputed': rows,
               'selection': 'four fixed diagnostic cases plus first16 SHA256-ranked remaining IDs; each recomputed twice',
               'ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
               'config_sha256': sha(config_path), 'audit_script_sha256': sha(__file__),
               'seconds': time.monotonic()-started, 'cpu_threads': 2, 'gpu': False, 'training': False,
               'limitation': 'Recomputes pinned object_features independently of extraction/chunk code; not an independent reimplementation of the feature formula.'}
    atomic_json(out / 'independent_audit.json', payload)
    print(json.dumps({k: v for k, v in payload.items() if k not in ['chunk_sha256', 'recomputed']}, indent=2))


if __name__ == '__main__':
    main()
