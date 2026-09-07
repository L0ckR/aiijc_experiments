"""Download completed development predictions and provenance without stopping VM."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='single19-aug')
    parser.add_argument('--output', default='outputs/single19_colab_aug_result')
    args = parser.parse_args()
    root = '/content/single19_aug'
    def run(command):
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        safe = re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(safe[-1500:])
        print(safe[-500:], flush=True)
        return safe
    names = ['complete.json', 'job_status.json', 'job.log', 'bundle_manifest.json',
             'images_complete.json', 'result/oof_image_fold_0.csv', 'result/history.json', 'result/config.json']
    with tempfile.TemporaryDirectory(prefix='single19-collect-') as directory:
        check = Path(directory) / 'check.py'
        check.write_text('from pathlib import Path\nimport json,hashlib\n'
            f'root=Path({root!r})\n'
            "if not (root/'complete.json').is_file():raise RuntimeError('Training not complete; leave worker alone')\n"
            "assert json.loads((root/'complete.json').read_text())['exitcode']==0\n"
            f'names={names!r}\n'
            "for name in names:\n"
            " with (root/name).open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()\n"
            " print('FILE '+json.dumps({'name':name,'sha256':digest}))\n")
        observed = run(['colab', 'exec', '-s', args.session, '-f', str(check), '--timeout', '60'])
        files = [json.loads(line[5:]) for line in observed.splitlines() if line.startswith('FILE ')]
    if {row['name'] for row in files} != set(names):
        raise ValueError('Incomplete remote artifact manifest')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for row in files:
        target = out / row['name']
        target.parent.mkdir(parents=True, exist_ok=True)
        run(['colab', 'download', '-s', args.session, root + '/' + row['name'], str(target)])
        with target.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                raise ValueError('Downloaded artifact hash mismatch: ' + row['name'])
    (out / 'download_manifest.json').write_text(json.dumps(files, indent=2))
    print('COLLECTED', str(out), 'VM retained; checkpoint remains remote', flush=True)


if __name__ == '__main__':
    main()
