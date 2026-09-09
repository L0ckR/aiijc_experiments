"""Wait for one existing pinned extractor, bind cache hashes, and run four fixed heads."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned source changed: ' + path)
    out = Path(cfg['report'])
    execution = out/'head_execution.json'
    if execution.exists():
        raise FileExistsError('Inspect existing watcher/head; never launch duplicate fits')
    launch = json.loads(Path(cfg['extract_launch']).read_text())
    template = json.loads(Path(cfg['head_template']).read_text())
    marker = Path(template['canonical_complete'])
    started = time.monotonic()
    def update(stage, **fields):
        execution.write_text(json.dumps({'stage': stage, 'elapsed_seconds': time.monotonic()-started, **fields}, indent=2)+'\n')
    try:
        update('waiting_features', extractor_pid=launch['pid'])
        while not marker.exists():
            command = Path('/proc')/str(launch['pid'])/'cmdline'
            if not command.exists() or 'scripts/extract_canonical_stat_screen.py' not in command.read_bytes().replace(b'\0', b' ').decode():
                raise RuntimeError('Pinned extractor ended without completion')
            if time.monotonic()-started > cfg['wait_timeout_seconds']:
                raise TimeoutError('Observation deadline exceeded; inspect original extractor, do not restart it')
            time.sleep(2)
        complete = json.loads(marker.read_text())
        if complete.get('status') != 'completed' or complete.get('rows') != 3074:
            raise ValueError('Incomplete canonical cache')
        # Only these two artifact hashes are bound now; all model choices were pinned before extraction completed.
        for path in [template['canonical_complete'], template['canonical_v2']]:
            template['input_sha256'][path] = sha(path)
        head_config = out/'head_config.json'
        if head_config.exists():
            raise FileExistsError('Bound configuration already exists')
        head_config.write_text(json.dumps(template, indent=2)+'\n')
        command = [sys.executable, '-u', 'scripts/benchmark_canonical_stat_screen.py', '--config', str(head_config)]
        with (out/'head_train.log').open('w') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            update('head_running', pid=child.pid, command=command, head_config_sha256=sha(head_config))
            code = child.wait()
        if code:
            raise RuntimeError('Head process exit: ' + str(code))
        result = Path(template['output'])/'results.json'
        if json.loads(result.read_text()).get('status') != 'completed':
            raise ValueError('Head results incomplete')
        update('completed', results=str(result), results_sha256=sha(result))
    except Exception as error:
        update('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
