"""Evaluate fixed three/seven-source stacks only after all producers complete."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import SOURCES, ids_sha256, load_predictions, sha256, validate_job, validate_plan
from scripts.run_nested_seven_queue_r02 import validate_completed


def logits(probability):
    probability = np.clip(probability, 1e-5, 1-1e-5)
    return np.log(probability/(1-probability))


def fixed_baseline(parts):
    # Quality reconciliation consumes all eleven columns of its separate source.
    return .5*parts[:, :, 0]+.5*parts[:, :, 1], (
        .45*parts[:, :10, 0]+.45*parts[:, :10, 1]+.1*parts[:, :10, 2])


def fit_meta(oof, labels, width, seed):
    models = []
    for j in range(11):
        if len(np.unique(labels[:, j])) == 1:
            models.append(float(labels[0, j]))
        else:
            model = LogisticRegression(C=.1, max_iter=2000, solver='lbfgs', class_weight=None, random_state=seed)
            model.fit(logits(oof[:, j, :width]), labels[:, j])
            models.append(model)
    return models


def meta_predict(models, parts, width):
    return np.column_stack([np.full(len(parts), model) if isinstance(model, float)
                            else model.predict_proba(logits(parts[:, j, :width]))[:, 1]
                            for j, model in enumerate(models)])


def bootstrap_delta(y, a, b, fold, iterations, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(fold == k) for k in range(3)]
    values = []
    for _ in range(iterations):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        values.append(competition_score(y[indices], a[indices])['score']-competition_score(y[indices], b[indices])['score'])
    return np.quantile(values, [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['report'])
    output = root/'evaluation'
    if output.exists():
        raise FileExistsError('Evaluation is immutable; no rescoring with altered recipes')
    for path, expected in config['input_sha256'].items():
        if sha256(path) != expected:
            raise ValueError('Pinned input changed: '+path)
    plan = json.loads(Path(config['splits']).read_text())
    validate_plan(plan)
    index = json.loads(Path(config['jobs']).read_text())
    if len(index) != 84:
        raise ValueError('All84 producer jobs required before evaluation')
    jobs, reports = {}, {}
    # No held scores, labels or meta fitting before complete producer validation.
    for entry in index:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Frozen job changed')
        job = json.loads(Path(entry['path']).read_text())
        validate_job(job, plan)
        reports[job['id']] = validate_completed(job, config, entry['path'])
        key = (job['outer'], job['role'], job['inner'], job['source'])
        if key in jobs:
            raise ValueError('Duplicate producer identity')
        jobs[key] = job
    ids = plan['item_ids']
    location = {value: k for k, value in enumerate(ids)}
    label_frame = pd.read_csv(config['labels'], dtype={'item_id': str}).set_index('item_id')
    y = label_frame.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    folds = np.empty(len(ids), dtype=int)
    methods = ('baseline3', 'stack3', 'stack7')
    binary = {name: np.zeros((len(ids), 11), dtype=np.int8) for name in methods}
    raw = {name: np.zeros((len(ids), 11), dtype=np.float64) for name in methods}
    direct_quality = {name: np.zeros(len(ids), dtype=np.float64) for name in methods}
    reconciled_quality = {name: np.zeros(len(ids), dtype=np.float64) for name in methods}
    saved, records = {}, []
    output.mkdir()
    models_dir = Path(config['model_root'])/'meta'
    models_dir.mkdir(exist_ok=False)
    started = time.monotonic()
    for outer in plan['outer_splits']:
        number = outer['outer']
        dev, cal, held = [outer[key] for key in ('dev_ids', 'cal_ids', 'held_ids')]
        yd, yc, yh = [label_frame.loc[rows, TARGET_COLUMNS].to_numpy(np.int8) for rows in (dev, cal, held)]
        dev_location = {value: k for k, value in enumerate(dev)}
        oof = np.full((len(dev), 11, 7), np.nan)
        cal_parts = np.empty((len(cal), 11, 7))
        held_parts = np.empty((len(held), 11, 7))
        for source_index, source in enumerate(SOURCES):
            for inner in outer['inner_splits']:
                job = jobs[number, 'inner', inner['inner'], source]
                probability = load_predictions(Path(job['output_dir'])/'predictions.npz', inner['val_ids'])
                oof[[dev_location[value] for value in inner['val_ids']], :, source_index] = probability
            job = jobs[number, 'dev', None, source]
            probability = load_predictions(Path(job['output_dir'])/'predictions.npz', cal+held)
            cal_parts[:, :, source_index], held_parts[:, :, source_index] = probability[:len(cal)], probability[len(cal):]
        if not np.isfinite(oof).all():
            raise ValueError('Incomplete inner OOF')
        cq, cd = fixed_baseline(cal_parts)
        hq, hd = fixed_baseline(held_parts)
        inputs = {'baseline3': (cq, cd, hq, hd)}
        for name, width in (('stack3', 3), ('stack7', 7)):
            fitted = fit_meta(oof, yd, width, config['meta_seed']+number)
            mc, mh = meta_predict(fitted, cal_parts, width), meta_predict(fitted, held_parts, width)
            inputs[name] = (mc, mc[:, :10], mh, mh[:, :10])
            joblib.dump({'models': fitted, 'sources': list(SOURCES[:width]), 'fit_ids': dev,
                         'fit_ids_sha256': ids_sha256(dev), 'cal_ids': cal, 'held_ids': held,
                         'method': 'same-label unscaled logits clip1e-5, LR C=.1, class_weight=None'},
                        models_dir/f'outer{number}_{name}.joblib')
        held_indices = [location[value] for value in held]
        folds[held_indices] = number
        for name, (qc, dc, qh, dh) in inputs.items():
            recipe = fit_block_calibration_v2(yc, qc, dc)
            prediction = apply_block_calibration_v2(qh, dh, recipe)
            binary[name][held_indices] = prediction
            raw[name][held_indices] = np.column_stack([dh, qh[:, 10]])
            direct_quality[name][held_indices] = qh[:, 10]
            qspec = recipe['quality']
            reconciled_quality[name][held_indices] = enforce_quality_consistency(
                qh, qspec['alpha'], qspec['rule'])[:, -1]
            records.append({'outer': number, 'method': name, 'recipe': recipe,
                            'metrics': competition_score(yh, prediction), 'calibration_ids_sha256': ids_sha256(cal)})
            for suffix, value in (('cal_q', qc), ('cal_d', dc), ('held_q', qh), ('held_d', dh)):
                saved[f'o{number}_{name}_{suffix}'] = value
        saved[f'o{number}_dev_inner_oof'] = oof
    pooled = {}
    for name in methods:
        _, _, f1, support = precision_recall_fscore_support(y, binary[name], average=None, zero_division=0)
        pooled[name] = {'metrics': competition_score(y, binary[name]), 'per_label': {
            label: ({'f1': float(f1[j]), 'support': int(support[j]),
                     'direct_quality_ap': float(average_precision_score(y[:, j], direct_quality[name])),
                     'reconciled_quality_ap': float(average_precision_score(y[:, j], reconciled_quality[name]))}
                    if j == 10 else
                    {'f1': float(f1[j]), 'support': int(support[j]),
                     'AP': float(average_precision_score(y[:, j], raw[name][:, j]))})
            for j, label in enumerate(TARGET_COLUMNS)}}
    comparisons = []
    for a, b in (('stack7', 'stack3'), ('stack3', 'baseline3'), ('stack7', 'baseline3')):
        comparisons.append({'candidate': a, 'baseline': b, 'delta': pooled[a]['metrics']['score']-pooled[b]['metrics']['score'],
                            'conditional_bootstrap95': bootstrap_delta(y, binary[a], binary[b], folds, config['bootstrap'], config['bootstrap_seed'])})
    np.savez_compressed(output/'predictions.npz', item_id=np.asarray(ids, dtype=str), labels=y, outer_fold=folds,
                        **{name+'_binary': value for name, value in binary.items()},
                        **{name+'_probability': value for name, value in raw.items()},
                        **{name+'_direct_quality': value for name, value in direct_quality.items()},
                        **{name+'_reconciled_quality': value for name, value in reconciled_quality.items()}, **saved)
    result = {'status': 'completed', 'rows': len(ids), 'producers': len(jobs), 'sources': list(SOURCES),
              'pooled': pooled, 'comparisons': comparisons, 'per_outer': records, 'seconds': time.monotonic()-started,
              'config_sha256': sha256(args.config), 'runner_sha256': sha256(__file__),
              'producer_report_sha256': {name: sha256(Path(jobs[report['outer'], report['role'], report['inner'], report['source']]['output_dir'])/'fit_report.json')
                                         for name, report in reports.items()},
              'meta_state_sha256': {p.name: sha256(p) for p in models_dir.iterdir()},
              'limitations': ['Fixed recipes reconstruct seven model families; historical supervised feature selections are excluded.',
                              'Original development objects/folds were reused; no pristine external or new LB evaluation.',
                              'Bootstrap intervals condition on fitted models and fixed splits; no training-seed uncertainty.']}
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'pooled': pooled, 'comparisons': comparisons}), flush=True)


if __name__ == '__main__':
    main()
