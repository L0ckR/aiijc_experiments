"""Supervise the restored experiment while streaming durable progress to the CLI."""
import json
import re
import subprocess
import sys
from pathlib import Path


def safe_progress(line):
    return re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', line)


def main(root=Path('/content/single19_aug')):
    root = Path(root)
    if not json.loads((root / 'drive_restore_complete.json').read_text())['complete']:
        raise RuntimeError('Verified cache restoration required')
    # Exclusive creation rejects duplicate dispatch even if its old PID is stale.
    with (root / 'job.pid').open('x') as pid_file:
        with (root / 'job.log').open('x') as log:
            process = subprocess.Popen(
                [sys.executable, '-u', 'scripts/single19_colab_runner.py'],
                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, bufsize=1,
            )
            pid_file.write(str(process.pid))
            pid_file.flush()
            print('TRAINING_DISPATCHED', process.pid, flush=True)
            for line in process.stdout:
                line = safe_progress(line)
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            result = process.wait()
    print('TRAINING_EXIT', result, flush=True)
    if result:
        raise RuntimeError('Training failed; inspect streamed job log')


if __name__ == '__main__':
    main()
