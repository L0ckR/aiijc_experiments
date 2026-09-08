"""Execute the preregistered training-only CUDA resource probes sequentially."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['report'])
    output = root/'resource_summary.json'
    if output.exists():
        raise FileExistsError('Resource probe summaries are immutable')
    records = []
    for path in config['resource_jobs']:
        job = json.loads(Path(path).read_text())
        log_path = root/(job['id']+'.log')
        with tempfile.TemporaryDirectory(prefix='s7p_', dir='/tmp') as ipc, log_path.open('x') as log:
            env = os.environ.copy()
            env.update(TMPDIR=ipc, TMP=ipc, TEMP=ipc, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
            process = subprocess.Popen([sys.executable, '-u', config['gpu_runner'], '--config', str(args.config),
                                        '--job', path, '--resource-probe'], stdout=log, stderr=subprocess.STDOUT, env=env)
            (root/'resource_status.json').write_text(json.dumps({'source': job['source'], 'pid': process.pid,
                                                                  'stage': 'running', 'started_at': datetime.now(timezone.utc).isoformat()}))
            code = process.wait()
        record = {'source': job['source'], 'exit_code': code, 'log': str(log_path)}
        result_path = Path(job['output_dir'])/'resource_report.json'
        if result_path.exists():
            record.update(result=json.loads(result_path.read_text()), source_file=str(result_path))
        records.append(record)
        print(json.dumps({'source': job['source'], 'exit_code': code, 'finite_update_pass': record.get('result', {}).get('finite_update_pass')}), flush=True)
    valid = all(r['exit_code'] == 0 and r.get('result', {}).get('finite_update_pass') is True for r in records)
    output.write_text(json.dumps({'status': 'PASS' if valid else 'needs_review', 'records': records,
                                  'no_score_or_full_fit': True}, indent=2)+'\n')
    (root/'resource_status.json').write_text(json.dumps({'stage': 'completed', 'all_finite_updates': valid}))


if __name__ == '__main__':
    main()
