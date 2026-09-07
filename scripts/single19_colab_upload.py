"""Verified resumable staging and one detached dispatch to the existing GPU VM."""
import argparse
import hashlib
import json
import re
import shutil
import shlex
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='single19-aug')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stage-only', action='store_true')
    parser.add_argument('--unbounded-cli', action='store_true', help='Opt out of the process-local Jupyter deadline fix')
    args = parser.parse_args()
    source = Path('outputs/single19_colab_aug')
    remote = '/content/single19_aug'
    metadata = json.loads((source / 'chunks.json').read_text())
    names = ['chunks.json'] + [r['name'] for r in metadata['chunks']]
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}
    cli = ['colab']
    if not args.unbounded_cli:
        executable = shutil.which('colab')
        if not executable: raise FileNotFoundError('colab executable not installed')
        first_line = Path(executable).read_text().splitlines()[0]
        if not first_line.startswith('#!'): raise ValueError('Cannot resolve Colab CLI interpreter')
        cli = shlex.split(first_line[2:]) + [str(Path(__file__).with_name('single19_colab_bounded.py').resolve())]
    def run(command):
        if command[0] == 'colab': command = cli + command[1:]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            raise RuntimeError('CLI command exceeded 120 seconds; inspect remote state before retry') from None
        safe = re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(safe[-1800:])
        print(safe[-600:], flush=True)
        return safe
    with tempfile.TemporaryDirectory(prefix='single19-colab-') as directory:
        probe = Path(directory) / 'prepare.py'
        probe.write_text('from pathlib import Path\nimport hashlib\n'
            f'p=Path({remote!r});p.mkdir(exist_ok={args.resume!r})\n'
            "if (p/'job.pid').exists(): raise RuntimeError('Existing job handle; inspect instead of restarting')\n"
            f'checksums={hashes!r}\n'
            'for name,digest in checksums.items():\n'
            ' path=p/name\n'
            " if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:print('MATCH '+name)\n"
            "print('READY')\n")
        observed = run(['colab', 'exec', '-s', args.session, '-f', str(probe), '--timeout', '60'])
        if not re.search(r'^READY\s*$', observed, re.MULTILINE):
            raise RuntimeError('Remote staging prepare did not emit READY; no upload attempted')
        matched = set(re.findall(r'^MATCH (.+)$', observed, re.MULTILINE))
        for number, name in enumerate(names, 1):
            if name not in matched:
                run(['colab', 'upload', '-s', args.session, str(source / name), f'{remote}/{name}'])
            print('STAGED', number, len(names), name, flush=True)
        if args.stage_only:
            return
        bootstrap = Path(directory) / 'bootstrap.py'
        bootstrap.write_text('from pathlib import Path\nimport hashlib,json,subprocess,sys,tarfile\n'
            f'root=Path({remote!r})\n'
            "if (root/'job.pid').exists():raise RuntimeError('Existing job handle; never duplicate')\n"
            "m=json.loads((root/'chunks.json').read_text())\n"
            "with (root/'bundle.tar.gz').open('wb') as out:\n"
            " for part in m['chunks']:\n"
            "  data=(root/part['name']).read_bytes()\n"
            "  if hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('Chunk hash mismatch')\n"
            '  out.write(data)\n'
            "with (root/'bundle.tar.gz').open('rb') as source:\n"
            " if hashlib.file_digest(source,'sha256').hexdigest()!=m['sha256']:raise ValueError('Archive hash mismatch')\n"
            "with tarfile.open(root/'bundle.tar.gz') as archive:archive.extractall(root,filter='data')\n"
            "log=(root/'job.log').open('w')\n"
            "p=subprocess.Popen([sys.executable,'scripts/single19_colab_runner.py'],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\n"
            "(root/'job.pid').write_text(str(p.pid))\n"
            "print('STARTED',p.pid)\n")
        run(['colab', 'exec', '-s', args.session, '-f', str(bootstrap), '--timeout', '60'])


if __name__ == '__main__':
    main()
