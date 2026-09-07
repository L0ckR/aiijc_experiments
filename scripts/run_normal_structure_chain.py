"""Finish the authorized cache -> independent audit -> fixed CPU head experiment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--head-config', required=True)
    parser.add_argument('--cache-config', required=True)
    parser.add_argument('--extractor-pid', type=int, required=True)
    args = parser.parse_args()
    head_config = Path(args.head_config)
    cfg = json.loads(head_config.read_text())
    out = Path(cfg['report'])
    cache = Path(json.loads(Path(args.cache_config).read_text())['output'])
    lock = (out / 'chain.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'pid': os.getpid(), 'started_unix': time.time(), 'stage': 'waiting_cache', 'steps': []}
    status_path = out / 'chain_status.json'
    atomic_json(status_path, status)
    try:
        while not (cache / 'results.json').exists():
            command = Path(f'/proc/{args.extractor_pid}/cmdline')
            if not command.exists() or b'normal_structure_full_cache.py' not in command.read_bytes():
                raise RuntimeError('Extractor no longer live and final results absent; no automatic restart')
            time.sleep(10)
        commands = [('audit', [sys.executable, 'scripts/audit_normal_structure_cache.py', '--config', args.cache_config])]
        for stage, command in commands:
            status['stage'] = stage
            with (out / 'cache_audit.log').open('a') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                status['steps'].append({'stage': stage, 'pid': child.pid, 'command': command})
                atomic_json(status_path, status)
                code = child.wait()
            status['steps'][-1]['exit_code'] = code
            if code:
                raise RuntimeError(f'{stage} exited {code}')
        audit = json.loads((cache / 'independent_audit.json').read_text())
        digest = hashlib.sha256(Path(cfg['extra_features']).read_bytes()).hexdigest()
        if audit['status'] != 'PASS' or audit['features_sha256'] != digest:
            raise RuntimeError('Independent cache audit hash does not match current cache')
        (out / 'config_before_cache_audit.json').write_bytes(head_config.read_bytes())
        cfg['audited_extra_sha256'] = digest
        atomic_json(head_config, cfg)
        card_path = out / 'experiment.json'
        card = json.loads(card_path.read_text())
        card.update(state='active', execution_status='running', decision={'status': 'EVALUATING_FIXED_PROTOCOL'})
        atomic_json(card_path, card)
        status['stage'] = 'training'
        command = [sys.executable, '-u', 'scripts/normal_structure_head_probe.py', '--config', args.head_config]
        with (out / 'train.log').open('a') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            status['steps'].append({'stage': 'training', 'pid': child.pid, 'command': command})
            atomic_json(status_path, status)
            code = child.wait()
        status['steps'][-1]['exit_code'] = code
        if code:
            raise RuntimeError(f'training exited {code}')
        if not (out / 'results.json').exists():
            raise RuntimeError('Training exited without results')
        status['stage'] = 'completed_pending_result_review'
        card = json.loads(card_path.read_text())
        card.update(state='historical', execution_status='completed', decision={'status': 'PENDING_INDEPENDENT_RESULT_REVIEW'})
        atomic_json(card_path, card)
    except Exception as exc:
        status['stage'] = 'failed'
        status['error'] = str(exc)
        raise
    finally:
        status['updated_unix'] = time.time()
        atomic_json(status_path, status)


if __name__ == '__main__':
    main()
