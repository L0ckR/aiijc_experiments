"""Finish a registered campaign: first checkpoint replay, GPU queue, then scoring.

Only orchestration is added here. The producer, splits, recipes and evaluator
remain pinned by the original experiment config. No failed fit is retried.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nested_seven_contract import sha256
from scripts.run_nested_seven_queue_r02 import validate_completed


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def validate_lane(state, digest, lane, terminal):
    if state.get('config_sha256') != digest or state.get('lane') != lane:
        raise ValueError('Queue identity/config mismatch')
    if state.get('failed') or state.get('status') == 'failed':
        raise RuntimeError('Producer queue failed: ' + lane)
    if state.get('status') in terminal:
        if state.get('active'):
            raise ValueError('Terminal queue still has active producers')
        if state['status'] == 'completed' and len(state['completed']) != state['total_jobs']:
            raise ValueError('Incomplete producer count at queue completion')
        return True
    if state.get('status') != 'running':
        raise ValueError('Unexpected queue state: ' + str(state.get('status')))
    return False


def live_queue(pid, runner, config, lane):
    proc = Path('/proc') / str(pid)
    try:
        command = (proc/'cmdline').read_bytes().split(b'\0')
        words = [part.decode() for part in command if part]
        return runner in words and config in words and '--lane' in words and lane in words
    except (FileNotFoundError, ProcessLookupError):
        return False


def require_replay(result):
    if (result.get('status') != 'completed' or result.get('passed') is not True
            or result.get('labels_read') is not False or result.get('fit_performed') is not False
            or result.get('raw_rtol') != 0 or result.get('raw_atol') != 1e-6
            or not 0 <= result.get('raw_max_abs', float('inf')) <= 1e-6):
        raise ValueError('Independent checkpoint replay failed its fixed contract')


def validate_previous_replay(previous, job_id, job, fit):
    replay = read_json(previous['path'])
    if sha256(previous['path']) != previous['sha256']:
        raise ValueError('Previous replay changed')
    require_replay(replay)
    if (replay['job_id'] != job_id
            or replay['fit_report_sha256'] != sha256(Path(job['output_dir'])/'fit_report.json')
            or replay['checkpoint_sha256'] != fit['checkpoint_sha256']
            or replay['predictions_sha256'] != fit['predictions_sha256']):
        raise ValueError('Previous replay does not cover current producer artifacts')
    return replay


def main(path):
    spec = read_json(path)
    config_path = spec['config']
    config = read_json(config_path)
    root = Path(config['report'])
    lock = (root/'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root/'supervisor_r03_status.json').exists():
        raise FileExistsError('Supervisor already attempted; preserve its record and inspect it')
    for filename, expected in spec['input_sha256'].items():
        if sha256(filename) != expected:
            raise ValueError('Supervisor pinned input changed: ' + filename)
    digest = sha256(config_path)
    status = dict(status='running', pid=os.getpid(), started_at=now(),
                  orchestration_sha256=sha256(path), config_sha256=digest, events=[])

    def event(stage, **details):
        status['stage'] = stage
        status['updated_at'] = now()
        status['events'].append(dict(at=now(), stage=stage, **details))
        write_json(root/'supervisor_r03_status.json', status)
        print(json.dumps(status['events'][-1]), flush=True)

    def wait_queue(lane, terminal, timeout):
        deadline = time.monotonic() + timeout
        while True:
            state = read_json(root/f'queue_{lane}.json')
            if validate_lane(state, digest, lane, terminal):
                return state
            if not live_queue(state['pid'], spec['queue_runner'], config_path, lane):
                # Re-read to cover an atomic terminal update immediately before exit.
                time.sleep(1)
                state = read_json(root/f'queue_{lane}.json')
                if validate_lane(state, digest, lane, terminal):
                    return state
                raise RuntimeError('Queue disappeared without terminal success: ' + lane)
            if time.monotonic() > deadline:
                raise TimeoutError('Queue wait exceeded registered timeout: ' + lane)
            time.sleep(10)

    def run(stage, command):
        event(stage + '_starting', command=command)
        with tempfile.TemporaryDirectory(prefix='s7s_', dir='/tmp') as ipc:
            env = os.environ.copy()
            env.update(TMPDIR=ipc, TMP=ipc, TEMP=ipc, OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            with (root/('continuation_r03_'+stage+'.log')).open('x') as log:
                child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                event(stage + '_running', child_pid=child.pid)
                code = child.wait()
        event(stage + '_finished', exit_code=code)
        if code != 0:
            raise RuntimeError(stage + ' exited with code ' + str(code))

    try:
        event('waiting_first_gpu')
        entries = read_json(config['jobs'])
        gpu_entries = [e for e in entries if e['lane'] == 'gpu']
        first_jobs = gpu_entries[:5]
        if ([e['id'] for e in first_jobs] != spec['checkpoint_gate_jobs']
                or len({read_json(e['path'])['source'] for e in first_jobs}) != 5):
            raise ValueError('Expected one first checkpoint from each of five GPU families')
        state = wait_queue('gpu', {'paused_after_limit'}, spec['first_wait_seconds'])
        expected_completed = set(spec['existing_completed_jobs'])
        if set(state['completed']) != expected_completed or not expected_completed <= {e['id'] for e in first_jobs}:
            raise ValueError('Continuation completion set differs from registered state')
        existing_reports = {}
        for entry in first_jobs:
            if entry['id'] in expected_completed:
                existing_reports[entry['id']] = validate_completed(read_json(entry['path']), config, entry['path'])
        for index, entry in enumerate(first_jobs):
            if entry['id'] not in expected_completed:
                run('first_fit_' + entry['id'], [sys.executable, '-u', spec['queue_runner'],
                    '--config', config_path, '--lane', 'gpu', '--limit', '1'])
            state = wait_queue('gpu', {'paused_after_limit'}, spec['first_wait_seconds'])
            expected_completed.add(entry['id'])
            if set(state['completed']) != expected_completed:
                raise ValueError('Unexpected first GPU completion set')
            previous = spec['verified_previous_replays'].get(entry['id'])
            if previous:
                fit = existing_reports[entry['id']]
                job = read_json(entry['path'])
                validate_previous_replay(previous, entry['id'], job, fit)
                event('checkpoint_replay_reused', job_id=entry['id'], replay_sha256=previous['sha256'])
                continue
            replay_output = root/'independent_audits_r03'/entry['id']
            run('replay_' + entry['id'], [sys.executable, '-u', spec['replay_runner'],
                '--config', config_path, '--job', entry['path'], '--output', str(replay_output),
                '--limit', '16', '--atol', '1e-6'])
            replay_path = replay_output/'replay.json'
            replay = read_json(replay_path)
            require_replay(replay)
            if replay.get('job_id') != entry['id']:
                raise ValueError('Replay job mismatch')
            event('checkpoint_replay_passed', job_id=entry['id'],
                  replay_sha256=sha256(replay_path), raw_max_abs=replay['raw_max_abs'])
        run('remaining_gpu', [sys.executable, '-u', spec['queue_runner'],
                             '--config', config_path, '--lane', 'gpu'])
        if not validate_lane(read_json(root/'queue_gpu.json'), digest, 'gpu', {'completed'}):
            raise ValueError('GPU queue returned without completion')
        event('waiting_cpu')
        wait_queue('cpu', {'completed'}, spec['cpu_wait_seconds'])
        run('nested_evaluation', [sys.executable, '-u', spec['evaluator'], '--config', config_path])
        results = root/'evaluation'/'results.json'
        if not results.is_file():
            raise FileNotFoundError('Evaluator did not save primary results')
        status['status'] = 'completed'
        event('completed', results_sha256=sha256(results))
    except BaseException as error:
        status['status'] = 'failed'
        event('failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--orchestration', required=True)
    main(parser.parse_args().orchestration)
