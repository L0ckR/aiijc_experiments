"""Fail-closed discovery and alignment of legacy prediction inputs."""
import csv
from pathlib import Path

import pandas as pd

from .paths import resolve_split_dir


def _read_csv_strict(path):
    path = Path(path)
    try:
        with path.open(newline='', encoding='utf-8-sig') as stream:
            header = next(csv.reader(stream), None)
        if not header or len(header) != len(set(header)):
            raise ValueError(f'CSV header must be non-empty and unique: {path}')
        return pd.read_csv(path, dtype={'item_id': str})
    except (pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError(f'Invalid CSV file: {path}') from error


def _read_ids(source):
    if isinstance(source, (str, Path)):
        path = Path(source)
        frame = _read_csv_strict(path)
    elif isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        frame = pd.DataFrame({'item_id': list(source)})
    if 'item_id' not in frame or len(frame) == 0:
        raise ValueError('Test IDs require a non-empty item_id column')
    ids = frame['item_id'].astype('string')
    if ids.isna().any() or (ids.str.strip().str.len() == 0).any() or not ids.is_unique:
        raise ValueError('Test item_id values must be non-empty and unique')
    return set(ids.astype(str))


def _authoritative_ids(data_path, resolved_root, override):
    if override is not None:
        return _read_ids(override)
    candidates = []
    for path in (Path(data_path) / 'test.csv', Path(resolved_root) / 'test.csv'):
        if path.is_file() and path.resolve() not in {p.resolve() for p in candidates}:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError('Expected test.csv in --data or the resolved data root; use --test-ids to override')
    sets = [_read_ids(path) for path in candidates]
    if any(value != sets[0] for value in sets[1:]):
        raise ValueError(f'Conflicting test.csv item_id sets: {[str(p) for p in candidates]}')
    return sets[0]


def read_prediction_inputs(data_path, resolved_root, test_ids=None):
    """Return sorted historical frame, unique PNG index, and exact geometry rows."""
    expected = _authoritative_ids(data_path, resolved_root, test_ids)
    split = resolve_split_dir(resolved_root, 'test')
    image_index = {}
    for path in split.rglob('*.png'):
        if path.stem.endswith('-checkpoint'):
            continue
        if path.stem in image_index:
            raise ValueError(f'Duplicate PNG item_id stem: {path.stem}')
        image_index[path.stem] = path
    if not image_index:
        raise ValueError('No test PNG inputs found')
    if set(image_index) != expected:
        raise ValueError('PNG item_id coverage differs from authoritative test IDs')

    geometry_path = Path(resolved_root) / 'test_features.csv'
    geometry = _read_csv_strict(geometry_path)
    if 'item_id' not in geometry or len(geometry) == 0:
        raise ValueError('test_features.csv requires a non-empty item_id column')
    geometry['item_id'] = geometry['item_id'].astype('string')
    if geometry.item_id.isna().any() or (geometry.item_id.str.strip().str.len() == 0).any() or not geometry.item_id.is_unique:
        raise ValueError('Geometry item_id values must be non-empty and unique')
    geometry['item_id'] = geometry.item_id.astype(str)
    if set(geometry.item_id) != expected:
        raise ValueError('Geometry item_id coverage differs from authoritative test IDs')

    ordered = sorted(image_index)
    frame = pd.DataFrame({'item_id': ordered})
    geometry = frame.merge(geometry, on='item_id', how='left', validate='one_to_one', sort=False)
    return frame, image_index, geometry
