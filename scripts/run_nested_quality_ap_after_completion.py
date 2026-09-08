"""Run additive AP diagnostics only after the frozen nested supervisor completes."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_pins(spec):
    for path, digest in spec['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Posthoc diagnostic source/config changed: ' + path)


def ready(supervisor, spec):
    if supervisor.get('config_sha256') != spec['config_sha256']:
        raise ValueError('Supervisor belongs to a different producer config')
    if supervisor.get('orchestration_sha256') != spec['orchestration_sha256']:
        raise ValueError('Unexpected supervisor orchestration')
    status = supervisor.get('status')
    if status == 'failed':
        raise RuntimeError('Nested supervisor failed; posthoc evaluation will not run')
    if status not in ('running', 'completed'):
        raise ValueError('Unexpected supervisor status')
    return status == 'completed'


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    check_pins(spec)
    status_path = Path(spec['status_path'])
    if status_path.exists():
        raise FileExistsError('Posthoc job already has state; use a new registered job spec')
    status = {'status': 'waiting', 'pid': os.getpid(), 'spec_sha256': sha(spec_path)}

    def write(**values):
        status.update(values, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_path)

    write()
    try:
        deadline = time.monotonic() + spec['max_wait_seconds']
        while True:
            # No held arrays, recipes, labels, or metrics are read while waiting.
            try:
                supervisor = json.loads(Path(spec['supervisor_status']).read_text())
            except json.JSONDecodeError:
                supervisor = None  # The existing supervisor writes its status in place.
            if supervisor is not None and ready(supervisor, spec):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Nested producer/evaluation completion was not confirmed')
            time.sleep(30)
        check_pins(spec)
        evaluation = Path(spec['evaluation'])
        events = supervisor.get('events', [])
        expected = events[-1].get('results_sha256') if events and events[-1].get('stage') == 'completed' else None
        if not expected or sha(evaluation/'results.json') != expected:
            raise ValueError('Completed supervisor result hash does not match evaluation')
        command = [sys.executable, spec['runner'], '--config', spec['config'],
                   '--evaluation', str(evaluation), '--output', spec['output']]
        write(status='running', command=command)
        subprocess.run(command, check=True)
        result = Path(spec['output'])/'quality_ap_addendum.json'
        write(status='completed', result=str(result), result_sha256=sha(result))
    except BaseException as error:
        write(status='failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    main(parser.parse_args().spec)
