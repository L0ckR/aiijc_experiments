"""Resumable producer queue; completed jobs are checksum-validated before reuse."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nested_seven_contract import ids_sha256, load_predictions, sha256, validate_job, validate_plan


def validate_completed(job, config, job_path):
    output = Path(job['output_dir'])
    report = json.loads((output/'fit_report.json').read_text())
    if report['status'] != 'completed' or report['job_id'] != job['id'] or report['source'] != job['source']:
        raise ValueError('Completed producer identity mismatch')
    if any(report[key] != job[key] for key in ('outer', 'inner', 'role', 'seed')):
        raise ValueError('Completed producer split or seed mismatch')
    actual_fit = report.get('fit_id_sha256', report.get('train_ids_sha256'))
    actual_predict = report.get('predict_id_sha256', report.get('predict_ids_sha256'))
    if actual_fit != ids_sha256(job['fit_ids']) or actual_predict != ids_sha256(job['predict_ids']):
        raise ValueError('Completed producer ID lineage mismatch')
    probability_file = output/'predictions.npz'
    if sha256(probability_file) != report.get('prediction_sha256', report.get('predictions_sha256')):
        raise ValueError('Completed producer prediction checksum mismatch')
    load_predictions(probability_file, job['predict_ids'])
    source_record = report.get('source_sha256')
    runner = config['cpu_runner'] if isinstance(source_record, dict) else config['gpu_runner']
    runner_hash = source_record.get('runner') if isinstance(source_record, dict) else source_record
    if runner_hash != config['input_sha256'][runner]:
        raise ValueError('Completed producer source changed')
    job_hash = source_record.get('job') if isinstance(source_record, dict) else report.get('job_sha256')
    if job_hash != sha256(job_path):
        raise ValueError('Completed producer job config changed')
    checkpoints = report.get('checkpoints')
    if checkpoints is None:
        checkpoints = [{'path': report['checkpoint'], 'sha256': report['checkpoint_sha256']}]
    for checkpoint in checkpoints:
        expected = checkpoint.get('sha256', checkpoint.get('model_state_sha256'))
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError('Missing completed checkpoint checksum')
        if 'sha256' in checkpoint and 'model_state_sha256' in checkpoint and checkpoint['sha256'] != checkpoint['model_state_sha256']:
            raise ValueError('Ambiguous completed checkpoint checksums')
        if sha256(checkpoint['path']) != expected:
            raise ValueError('Completed checkpoint checksum mismatch')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--lane', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['report'])
    root.mkdir(parents=True, exist_ok=True)
    lock_file = (root/f'queue_{args.lane}.lock').open('a')
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for path, expected in config['input_sha256'].items():
        if sha256(path) != expected:
            raise ValueError('Pinned input changed: '+path)
    plan = json.loads(Path(config['splits']).read_text())
    validate_plan(plan)
    jobs = [entry for entry in json.loads(Path(config['jobs']).read_text()) if entry['lane'] == args.lane]
    job_data = {}
    for entry in jobs:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Frozen job checksum changed')
        job = json.loads(Path(entry['path']).read_text())
        validate_job(job, plan)
        job_data[entry['id']] = job
    mutex = threading.Lock()
    stop = threading.Event()
    state = {'pid': os.getpid(), 'lane': args.lane, 'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
             'config_sha256': sha256(args.config), 'total_jobs': len(jobs), 'completed': {}, 'active': {}, 'failed': {}}

    def update():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        tmp = root/f'queue_{args.lane}.tmp'
        tmp.write_text(json.dumps(state, indent=2)+'\n')
        tmp.replace(root/f'queue_{args.lane}.json')

    pending = []
    for entry in jobs:
        job = job_data[entry['id']]
        if (Path(job['output_dir'])/'fit_report.json').exists():
            completed = validate_completed(job, config, entry['path'])
            state['completed'][entry['id']] = {'seconds': completed['seconds'], 'reused_verified': True}
        elif Path(job['output_dir']).exists() or Path(job['checkpoint_dir']).exists():
            raise FileExistsError('Incomplete job requires an explicit new attempt: '+entry['id'])
        else:
            pending.append(entry)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError('Positive limit required')
        pending = pending[:args.limit]
    update()

    def execute(entry):
        if stop.is_set():
            return
        job = job_data[entry['id']]
        runner = config['cpu_runner'] if args.lane == 'cpu' else config['gpu_runner']
        log_dir = root/'job_logs'
        log_dir.mkdir(exist_ok=True)
        command = [sys.executable, '-u', runner, '--config', str(args.config), '--job', entry['path']]
        started = time.monotonic()
        # Only tiny IPC files use /tmp; weights and all CUDA caches remain external.
        with tempfile.TemporaryDirectory(prefix='s7_', dir='/tmp') as ipc, (log_dir/(entry['id']+'.log')).open('x') as log:
            env = os.environ.copy()
            threads = str(config['cpu_threads_per_job'] if args.lane == 'cpu' else config['gpu_cpu_threads'])
            env.update(TMPDIR=ipc, TMP=ipc, TEMP=ipc, OMP_NUM_THREADS=threads,
                       OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads, PYTHONUNBUFFERED='1')
            if args.lane == 'cpu':
                env['CUDA_VISIBLE_DEVICES'] = ''
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            with mutex:
                state['active'][entry['id']] = {'pid': process.pid, 'started_at': datetime.now(timezone.utc).isoformat(), 'command': command}
                update()
            code = process.wait()
        try:
            if code != 0:
                raise RuntimeError('Producer exit code '+str(code))
            report = validate_completed(job, config, entry['path'])
            with mutex:
                state['completed'][entry['id']] = {'seconds': report['seconds'], 'wall_seconds': time.monotonic()-started,
                                                   'fit_report_sha256': sha256(Path(job['output_dir'])/'fit_report.json')}
                del state['active'][entry['id']]
                update()
                print(json.dumps({'completed': entry['id'], 'done': len(state['completed']), 'total': len(jobs)}), flush=True)
        except Exception as error:
            stop.set()
            with mutex:
                state['failed'][entry['id']] = {'error': str(error), 'exit_code': code, 'wall_seconds': time.monotonic()-started}
                state['active'].pop(entry['id'], None)
                update()
            raise

    failures = []
    workers = int(config['cpu_parallel_jobs']) if args.lane == 'cpu' else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(execute, entry) for entry in pending]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(type(error).__name__)
    state['status'] = 'failed' if failures else ('completed' if len(state['completed']) == len(jobs) else 'paused_after_limit')
    update()
    if failures:
        raise RuntimeError('Producer queue failed; inspect lane and job logs')


if __name__ == '__main__':
    main()
