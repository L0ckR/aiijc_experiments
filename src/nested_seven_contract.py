"""Split and artifact contracts for the nested seven-source validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SOURCES = (
    'siglip_current', 'dino_current', 'stat_current', 'convnext_base',
    'convnext_run_a', 'convnext_geometry', 'convnext_run_b',
)
CPU_SOURCES = ('stat_current', 'convnext_geometry')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ids_sha256(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def unique_ids(values):
    if not isinstance(values, list) or not values or any(not isinstance(x, str) or not x for x in values):
        raise ValueError('IDs must be a nonempty list of nonempty strings')
    if len(set(values)) != len(values):
        raise ValueError('Duplicate IDs')
    return set(values)


def validate_plan(plan):
    if plan.get('schema') != 'nested_seven_splits_v1':
        raise ValueError('Unknown split schema')
    all_ids = unique_ids(plan['item_ids'])
    outer = plan['outer_splits']
    if len(outer) != 3 or [x['outer'] for x in outer] != [0, 1, 2]:
        raise ValueError('Exactly three ordered outer folds required')
    held_seen = set()
    for row in outer:
        dev, cal, held = [unique_ids(row[key]) for key in ('dev_ids', 'cal_ids', 'held_ids')]
        if dev & cal or dev & held or cal & held or dev | cal | held != all_ids:
            raise ValueError('Outer split leakage or coverage mismatch')
        if held_seen & held:
            raise ValueError('Outer-held duplication')
        held_seen |= held
        inner_seen = set()
        if len(row['inner_splits']) != 3:
            raise ValueError('Exactly three inner folds required')
        for k, inner in enumerate(row['inner_splits']):
            if inner['inner'] != k:
                raise ValueError('Inner order mismatch')
            fit, val = unique_ids(inner['fit_ids']), unique_ids(inner['val_ids'])
            if fit & val or fit | val != dev or inner_seen & val:
                raise ValueError('Inner split leakage or coverage mismatch')
            inner_seen |= val
        if inner_seen != dev:
            raise ValueError('Inner OOF incomplete')
    if held_seen != all_ids:
        raise ValueError('Outer OOF incomplete')


def validate_job(job, plan):
    if job['source'] not in SOURCES or type(job['outer']) is not int or job['outer'] not in range(3):
        raise ValueError('Unknown producer or outer fold')
    row = plan['outer_splits'][job['outer']]
    if job['role'] == 'inner':
        if type(job['inner']) is not int or job['inner'] not in range(3):
            raise ValueError('Unknown inner fold')
        inner = row['inner_splits'][job['inner']]
        fit, predict = inner['fit_ids'], inner['val_ids']
    elif job['role'] == 'dev' and job['inner'] is None:
        fit, predict = row['dev_ids'], row['cal_ids'] + row['held_ids']
    else:
        raise ValueError('Unknown producer job role')
    if job['fit_ids'] != fit or job['predict_ids'] != predict:
        raise ValueError('Job IDs differ from frozen split plan')
    if unique_ids(fit) & unique_ids(predict):
        raise ValueError('Producer fit/prediction leakage')
    if job['fit_ids_sha256'] != ids_sha256(fit) or job['predict_ids_sha256'] != ids_sha256(predict):
        raise ValueError('Job ID checksum mismatch')


def load_predictions(path, expected_ids):
    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays['item_id'].astype(str).tolist()
        probability = arrays['probability'].astype(np.float64)
    if ids != expected_ids or probability.shape != (len(expected_ids), 11):
        raise ValueError('Prediction order, shape, or coverage mismatch')
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError('Invalid probability values')
    return probability
