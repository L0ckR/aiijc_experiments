"""Pinned, label-free assembly for the nested conditional-expert experiment."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import (
    SOURCES, ids_sha256, load_predictions, sha256, validate_job, validate_plan,
)


def read_json(path):
    return json.loads(Path(path).read_text())


def recheck_inputs(config):
    for path, expected in config['input_sha256'].items():
        if sha256(path) != expected:
            raise ValueError(f'Changed input: {path}')


def probability_logit(probability):
    probability = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError('Invalid expert probability')
    clipped = np.clip(probability, 1e-5, 1-1e-5)
    return np.log(clipped/(1-clipped))


def meta_probability(models, sources):
    return np.column_stack([
        np.full(len(sources), model) if isinstance(model, float)
        else model.predict_proba(probability_logit(sources[:, label, :]))[:, 1]
        for label, model in enumerate(models)
    ])


def load_inputs(config):
    """Assemble features and baseline without accessing any target arrays."""
    recheck_inputs(config)
    plan = read_json(config['splits'])
    validate_plan(plan)
    parent = read_json(config['parent_results'])
    audit = read_json(config['parent_audit'])
    if parent['status'] != 'completed' or parent['sources'] != list(SOURCES):
        raise ValueError('Parent status/source ordering')
    if audit.get('status') not in ('PASS', 'passed', 'pass'):
        raise ValueError('Parent completion audit did not pass')
    if audit['results_sha256'] != sha256(config['parent_results']) or audit['predictions_sha256'] != sha256(config['parent_predictions']):
        raise ValueError('Parent audit does not bind these result/prediction files')
    ids = plan['item_ids']
    position = {item: i for i, item in enumerate(ids)}
    if len(config['raw87_columns']) != 87 or len(set(config['raw87_columns'])) != 87:
        raise ValueError('87 fixed, unique geometry columns required')
    if any('output' in column.lower() or column in TARGET_COLUMNS for column in config['raw87_columns']):
        raise ValueError('Target-bearing context column')
    geometry_frame = pd.read_csv(config['geometry'], dtype={'item_id': str}).set_index('item_id')
    if not geometry_frame.index.is_unique or set(geometry_frame.index) != set(ids):
        raise ValueError('Geometry IDs')
    # A fixed missing-value convention, not a transform fit on cal or held rows.
    geometry = (geometry_frame.loc[ids, config['raw87_columns']]
                .replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32))
    cache_config = read_json(config['visual_config'])
    if cache_config.get('weights_frozen') is not True or cache_config.get('no_labels_used') is not True:
        raise ValueError('Visual context must be the original unsupervised frozen encoder')
    view_ids = pd.read_csv(config['visual_ids'], dtype={'item_id': str}).item_id.tolist()
    if len(view_ids) != len(ids) or len(set(view_ids)) != len(ids) or set(view_ids) != set(ids):
        raise ValueError('Visual cache IDs')
    view_index = pd.Index(view_ids).get_indexer(ids)
    views = np.load(config['visual_cache'], mmap_mode='r', allow_pickle=False)
    if views.shape != (8964, 6, 2304) or views.dtype != np.float16:
        raise ValueError('Unexpected frozen visual cache')
    visual = np.empty((len(ids), 2304), dtype=np.float32)
    for start in range(0, len(ids), 128):
        selected = np.asarray(views[view_index[start:start+128]], dtype=np.float32)
        if not np.isfinite(selected).all():
            raise ValueError('Nonfinite visual descriptor')
        visual[start:start+128] = selected.mean(axis=1, dtype=np.float32)
    jobs = {}
    for entry in read_json(config['jobs_index']):
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Parent job index hash')
        job = read_json(entry['path'])
        validate_job(job, plan)
        path = Path(job['output_dir'])
        report = read_json(path/'fit_report.json')
        if sha256(path/'fit_report.json') != parent['producer_report_sha256'][job['id']]:
            raise ValueError('Producer report is not bound by parent')
        if report['status'] != 'completed' or report['source'] != job['source']:
            raise ValueError('Incomplete/wrong producer')
        if report.get('columns', report.get('target_columns')) != TARGET_COLUMNS:
            raise ValueError('Producer label order')
        fit_hash = report.get('train_ids_sha256', report.get('fit_id_sha256'))
        pred_hash = report.get('predict_ids_sha256', report.get('predict_id_sha256'))
        if fit_hash != ids_sha256(job['fit_ids']) or pred_hash != ids_sha256(job['predict_ids']):
            raise ValueError('Producer split mismatch')
        expected_hash = report.get('predictions_sha256', report.get('prediction_sha256'))
        if sha256(path/'predictions.npz') != expected_hash:
            raise ValueError('Producer prediction hash')
        key = (job['outer'], job['role'], job['inner'], job['source'])
        if key in jobs:
            raise ValueError('Duplicate producer job')
        jobs[key] = (job, load_predictions(path/'predictions.npz', job['predict_ids']))
    if len(jobs) != 84:
        raise ValueError('Require all 84 completed producers')
    result = {'plan': plan, 'sources': list(SOURCES), 'outers': []}
    with np.load(config['parent_predictions'], allow_pickle=False) as saved:
        if saved['item_id'].astype(str).tolist() != ids:
            raise ValueError('Baseline canonical IDs')
        baseline = saved['stack7_binary'].copy()
        if baseline.dtype != np.int8 or baseline.shape != (8964, 11) or not np.isin(baseline, (0, 1)).all():
            raise ValueError('Baseline binary representation')
        result['baseline_binary'] = baseline
        result['baseline_probability'] = saved['stack7_probability'].copy()
        bp = result['baseline_probability']
        if bp.dtype != np.float64 or bp.shape != (8964, 11) or not np.isfinite(bp).all() or (bp < 0).any() or (bp > 1).any():
            raise ValueError('Baseline probability shape/range')
        for split in plan['outer_splits']:
            outer = split['outer']
            dev, cal, held = [split[key+'_ids'] for key in ('dev', 'cal', 'held')]
            local = {item: i for i, item in enumerate(dev)}
            oof = np.full((len(dev), 11, 7), np.nan)
            ch = np.empty((len(cal)+len(held), 11, 7), dtype=np.float64)
            inner_id = np.full(len(dev), -1, dtype=np.int8)
            for inner in split['inner_splits']:
                take = np.asarray([local[item] for item in inner['val_ids']])
                inner_id[take] = inner['inner']
                for source_index, source in enumerate(SOURCES):
                    _, probability = jobs[outer, 'inner', inner['inner'], source]
                    oof[take, :, source_index] = probability
            for source_index, source in enumerate(SOURCES):
                _, probability = jobs[outer, 'dev', None, source]
                ch[:, :, source_index] = probability
            if not np.array_equal(oof, saved[f'o{outer}_dev_inner_oof']) or (inner_id < 0).any():
                raise ValueError('Reconstructed inner-OOF differs from audited parent')
            meta_path = config['meta_models'][str(outer)]
            if sha256(meta_path) != parent['meta_state_sha256'][f'outer{outer}_stack7.joblib']:
                raise ValueError('Parent meta-model identity')
            payload = joblib.load(meta_path)
            if payload['sources'] != list(SOURCES) or payload['fit_ids'] != dev or payload['cal_ids'] != cal or payload['held_ids'] != held or payload['fit_ids_sha256'] != ids_sha256(dev):
                raise ValueError('Meta-model source or split metadata')
            if payload['method'] != 'same-label unscaled logits clip1e-5, LR C=.1, class_weight=None':
                raise ValueError('Unknown parent meta method')
            meta = payload['models']
            # Preserve original parent batch sizes for the CPU logistic kernels.
            cq = meta_probability(meta, ch[:len(cal)])
            hq = meta_probability(meta, ch[len(cal):])
            if not np.array_equal(cq, saved[f'o{outer}_stack7_cal_q']) or not np.array_equal(hq, saved[f'o{outer}_stack7_held_q']):
                raise ValueError('Reconstructed Stack7 aggregate differs from parent')
            recipe_row = next(row for row in parent['per_outer'] if row['outer'] == outer and row['method'] == 'stack7')
            if recipe_row['calibration_ids_sha256'] != ids_sha256(cal):
                raise ValueError('Parent calibration IDs')
            recipe = recipe_row['recipe']
            held_positions = np.asarray([position[item] for item in held], dtype=np.int64)
            if not np.all(saved['outer_fold'][held_positions] == outer):
                raise ValueError('Held fold alignment')
            if not np.array_equal(bp[held_positions], hq):
                raise ValueError('Global and per-outer baseline raw mismatch')
            if not np.array_equal(apply_block_calibration_v2(hq, hq[:, :10], recipe), baseline[held_positions]):
                raise ValueError('Frozen Stack7 binary replay')
            combined_ids = dev+cal+held
            combined_positions = np.asarray([position[item] for item in combined_ids])
            all_sources = np.concatenate((oof, ch))
            features = np.concatenate((probability_logit(all_sources).reshape(len(ids), 77),
                                       geometry[combined_positions], visual[combined_positions]), axis=1)
            if features.shape != (8964, 2468) or not np.isfinite(features).all():
                raise ValueError('Router context shape or values')
            result['outers'].append({
                'outer': outer, 'dev_ids': dev, 'cal_ids': cal, 'held_ids': held,
                'features': features, 'expert_quality': all_sources[:, 10, :].copy(),
                'baseline_cal_q': cq, 'baseline_held_q': hq, 'baseline_recipe': recipe,
                'held_positions': held_positions, 'inner_id': inner_id,
            })
    recheck_inputs(config)
    return result
