"""Run the missing strong-model folds, then assemble ID-checked full OOF files."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def merge_oof(sources, output, labels_path, folds_path):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from src.config import TARGET_COLUMNS
    labels = pd.read_csv(labels_path, dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv(folds_path, dtype={'item_id': str}).set_index('item_id')
    columns = ['p_' + c for c in TARGET_COLUMNS]
    if not labels.index.is_unique or not folds.index.is_unique or set(labels.index) != set(folds.index):
        raise ValueError('Label/fold ID contract')
    pieces = []
    for source in sources:
        part = pd.read_csv(source['path'], dtype={'item_id': str}).set_index('item_id')
        expected = set(folds.index[folds['fold'] == source['fold']])
        if not part.index.is_unique or set(part.index) != expected or list(part.columns) != columns:
            raise ValueError('Source ID/fold/target contract: ' + source['path'])
        if not np.isfinite(part.to_numpy()).all() or not part.ge(0).all().all() or not part.le(1).all().all():
            raise ValueError('Invalid probabilities')
        pieces.append(part)
    merged = pd.concat(pieces)
    if not merged.index.is_unique or set(merged.index) != set(labels.index):
        raise ValueError('Full OOF coverage or overlap')
    merged = merged.loc[labels.index]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    merged.to_csv(output)
    return {'rows': len(merged), 'sha256': digest(output), 'sources': [dict(s, sha256=digest(s['path'])) for s in sources]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    config = json.loads(Path(args.config).read_text())
    report = Path(config['report'])
    status_path = report / 'status.json'
    lock = open(report / 'queue.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if status_path.exists():
        raise FileExistsError('Existing queue status: inspect rather than restart')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    status = {'pid': os.getpid(), 'started_at': now(), 'execution_status': 'running',
              'device': torch.cuda.get_device_name(0), 'stages': [], 'assemblies': {}}
    write_json(status_path, status)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    failures = []
    for job in config['jobs']:
        card_path = Path(job['card'])
        card = json.loads(card_path.read_text())
        card.update(state='active', execution_status='running', updated_at=now())
        write_json(card_path, card)
        error = None
        for stage in job['stages']:
            if shutil.disk_usage(ROOT).free < 6 * 2**30:
                error = 'Less than 6 GiB free; no destructive cleanup attempted'
                break
            record = {'job': job['id'], 'stage': stage['name'], 'started_at': now(), 'command': stage['command']}
            status['stages'].append(record)
            with open(stage['log'], 'a') as log:
                child = subprocess.Popen(stage['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                record['pid'] = child.pid
                status['active_job'] = job['id']
                status['active_stage'] = stage['name']
                write_json(status_path, status)
                code = child.wait()
            record.update(exit_code=code, finished_at=now())
            write_json(status_path, status)
            if code:
                error = 'Stage failed: ' + stage['name'] + ', exit=' + str(code)
                break
        card = json.loads(card_path.read_text())
        card.update(updated_at=now(), state='blocked' if error else 'historical', execution_status='failed' if error else 'completed')
        card['decision'] = error or 'Fold training completed; OOF assembly is development evidence, no automatic promotion.'
        if error:
            failures.append({'job': job['id'], 'error': error})
        else:
            card['artifacts']['model_output'] = job['model_output']
            history = json.loads((Path(job['model_output']) / 'history.json').read_text())
            write_json(card_path.parent / 'results.json', {'history': history, 'protocol': 'Validation-selected checkpoint and calibration; not independent score', 'finished_at': now()})
            card['artifacts']['results'] = str(card_path.parent / 'results.json')
        write_json(card_path, card)
        # Emit each backbone's complete OOF as soon as its last missing fold is ready.
        for family, sources in config['assembly_sources'].items():
            if family not in status['assemblies'] and all(Path(s['path']).exists() for s in sources):
                try:
                    status['assemblies'][family] = merge_oof(sources, report / ('oof_' + family + '.csv'), config['labels'], config['folds'])
                except Exception as exc:
                    failures.append({'assembly': family, 'error': str(exc)})
                write_json(status_path, status)
    status.update(execution_status='failed' if failures else 'completed', finished_at=now(), failures=failures, active_job=None, active_stage=None)
    write_json(status_path, status)
    card_path = report / 'experiment.json'
    card = json.loads(card_path.read_text())
    card.update(state='blocked' if failures else 'historical', execution_status=status['execution_status'], updated_at=now())
    card['decision'] = 'Inspect failed stages; do not use incomplete OOF' if failures else 'Full OOF ready for separately calibrated CPU analysis; no automatic submission'
    for family in status['assemblies']:
        card['artifacts']['oof_' + family] = str(report / ('oof_' + family + '.csv'))
    write_json(card_path, card)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
