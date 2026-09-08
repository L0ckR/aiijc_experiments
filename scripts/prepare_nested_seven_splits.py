"""Prepare immutable producer jobs before any model fit or score is run."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import SOURCES, CPU_SOURCES, ids_sha256, sha256, validate_job, validate_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--folds', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20260908)
    args = parser.parse_args()
    if (args.report/'splits.json').exists() or (args.report/'jobs').exists():
        raise FileExistsError('Prepared splits and jobs are immutable')
    frame = pd.read_csv(args.labels, dtype={'item_id': str}).set_index('item_id').sort_index()
    if len(frame) != 8964 or not frame.index.is_unique:
        raise ValueError('Canonical training ID contract')
    ids = frame.index.to_numpy(str)
    labels = frame[TARGET_COLUMNS].to_numpy(np.int8)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Binary label contract')
    folds = pd.read_csv(args.folds, dtype={'item_id': str}).set_index('item_id')
    if not folds.index.is_unique or set(folds.index) != set(ids):
        raise ValueError('Canonical fold coverage')
    fold = folds.loc[ids, 'fold'].to_numpy(int)
    if set(fold) != {0, 1, 2}:
        raise ValueError('Expected original three folds')
    plan = {'schema': 'nested_seven_splits_v1', 'item_ids': ids.tolist(), 'seed': args.seed,
            'sources': list(SOURCES), 'created_at': datetime.now(timezone.utc).isoformat(),
            'input_sha256': {str(args.labels): sha256(args.labels), str(args.folds): sha256(args.folds)},
            'outer_splits': []}
    for outer in range(3):
        train, held = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        parts = list(MultilabelStratifiedKFold(3, shuffle=True, random_state=args.seed+outer).split(train, labels[train]))
        dev, cal = train[parts[0][0]], train[parts[0][1]]
        inner = list(MultilabelStratifiedKFold(3, shuffle=True, random_state=args.seed+outer).split(dev, labels[dev]))
        plan['outer_splits'].append({'outer': outer, 'dev_ids': ids[dev].tolist(), 'cal_ids': ids[cal].tolist(),
                                     'held_ids': ids[held].tolist(), 'inner_splits': [
                                         {'inner': k, 'fit_ids': ids[dev[fit]].tolist(), 'val_ids': ids[dev[val]].tolist()}
                                         for k, (fit, val) in enumerate(inner)]})
    validate_plan(plan)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report/'jobs').mkdir()
    (args.report/'splits.json').write_text(json.dumps(plan, indent=2)+'\n')
    index = []
    for outer in plan['outer_splits']:
        roles = [('inner', k, x['fit_ids'], x['val_ids']) for k, x in enumerate(outer['inner_splits'])]
        roles.append(('dev', None, outer['dev_ids'], outer['cal_ids']+outer['held_ids']))
        for role, inner, fit, predict in roles:
            for si, source in enumerate(SOURCES):
                job_id = f"o{outer['outer']}_{'i'+str(inner) if role=='inner' else 'dev'}_{source}"
                job = {'id': job_id, 'source': source, 'outer': outer['outer'], 'inner': inner, 'role': role,
                       'fit_ids': fit, 'predict_ids': predict,
                       'fit_ids_sha256': ids_sha256(fit), 'predict_ids_sha256': ids_sha256(predict),
                       'seed': 42+outer['outer']*1000+(inner if inner is not None else 3)*100+si,
                       'output_dir': str(args.report/'fits'/job_id), 'checkpoint_dir': str(args.models/job_id)}
                validate_job(job, plan)
                job_path = args.report/'jobs'/f'{job_id}.json'
                job_path.write_text(json.dumps(job, indent=2)+'\n')
                index.append({'id': job_id, 'source': source, 'lane': 'cpu' if source in CPU_SOURCES else 'gpu',
                              'path': str(job_path), 'sha256': sha256(job_path)})
    (args.report/'jobs.json').write_text(json.dumps(index, indent=2)+'\n')
    print(json.dumps({'status': 'prepared', 'jobs': len(index), 'gpu': sum(x['lane']=='gpu' for x in index),
                      'cpu': sum(x['lane']=='cpu' for x in index), 'splits_sha256': sha256(args.report/'splits.json')}))


if __name__ == '__main__':
    main()
