"""Run a bounded device probe without recording Colab credentials or proxy URLs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    output = Path(cfg['output'])
    if (output / 'results.json').exists():
        raise FileExistsError('Use a new resource run')
    for name, expected in cfg['input_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    started = time.monotonic()
    result = {'session': cfg['session'], 'training_run': False, 'data_uploaded': False}
    try:
        process = subprocess.run([cfg['cli'], 'exec', '--session', cfg['session'],
                                  '--file', cfg['probe'], '--timeout', '30'],
                                 capture_output=True, text=True, timeout=45)
        content = process.stdout + process.stderr
        device = []
        for line in process.stdout.splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and 'cuda' in value:
                device.append({key: value.get(key) for key in ('cuda', 'device')})
        result.update(exit_code=process.returncode, device_records=device,
                      reported_http_statuses=sorted(set(re.findall(r'\b(?:400|401|403|404|408|429|500|502|503|504)\b', content))) if process.returncode else [])
        result['status'] = 'completed' if process.returncode == 0 and any(row['cuda'] is True for row in device) else 'failed'
    except subprocess.TimeoutExpired:
        result.update(status='failed', error='device_probe_timeout')
    result.update(seconds=time.monotonic()-started, input_sha256=cfg['input_sha256'],
                  config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest())
    (output / 'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
