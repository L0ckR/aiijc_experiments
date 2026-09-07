"""Stage only the existing rclone executable; never inspect authentication."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', required=True)
    parser.add_argument('--reuse-bundle', action='store_true')
    parser.add_argument('--bounded-exec', action='store_true', help='Use process-local SDK deadline workaround for exec calls')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.session):
        raise ValueError('Invalid session name')
    source = Path('/home/lockr/.local/bin/rclone')
    out = Path('outputs/single19_drive_tools_v1')
    if args.reuse_bundle:
        metadata = json.loads((out / 'manifest.json').read_text())
        pieces = metadata['chunks']
        if digest(source) != metadata['binary_sha256'] or digest(out / 'rclone.gz') != metadata['gzip_sha256']:
            raise ValueError('Existing bundle does not match source binary or gzip hash')
        for part in pieces:
            if digest(out / part['name']) != part['sha256'] or (out / part['name']).stat().st_size != part['bytes']:
                raise ValueError('Existing bundle chunk integrity failure')
    else:
        out.mkdir(parents=True, exist_ok=False)
        with source.open('rb') as stream, gzip.open(out / 'rclone.gz', 'wb', compresslevel=6) as archive:
            shutil.copyfileobj(stream, archive, length=1024 * 1024)
        pieces = []
        with (out / 'rclone.gz').open('rb') as stream:
            while data := stream.read(4 * 1024 * 1024):
                name = f'rclone.part.{len(pieces):03d}'
                (out / name).write_bytes(data)
                pieces.append({'name': name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
        metadata = {'binary_sha256': digest(source), 'binary_bytes': source.stat().st_size,
                    'gzip_sha256': digest(out / 'rclone.gz'), 'gzip_bytes': (out / 'rclone.gz').stat().st_size,
                    'chunks': pieces}
        (out / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    print('PREPARED', json.dumps({k: v for k, v in metadata.items() if k != 'chunks'}), 'chunks', len(pieces), flush=True)
    def run(command):
        if args.bounded_exec and command[:2] == ['colab', 'exec']:
            command = ['/home/lockr/.local/share/uv/tools/google-colab-cli/bin/python',
                       str(Path('scripts/single19_colab_bounded.py').resolve()), *command[1:]]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        safe = re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(safe[-1600:])
        print(safe[-800:], flush=True)
        return safe
    remote = '/content/single19_tools'
    with tempfile.TemporaryDirectory(prefix='single19-drive-tools-') as directory:
        prepare = Path(directory) / 'prepare.py'
        prepare.write_text('from pathlib import Path\nimport hashlib\n'
            f'root=Path({remote!r});root.mkdir(exist_ok=True)\n'
            "binary=root/'rclone'\n"
            f'expected={metadata["binary_sha256"]!r}\n'
            "if binary.exists():\n"
            " with binary.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()\n"
            " if actual!=expected:raise ValueError('Existing binary differs; no overwrite')\n"
            "print('TOOLS_DIRECTORY_READY')\n")
        run(['colab', 'exec', '-s', args.session, '-f', str(prepare), '--timeout', '60'])
        for name in ['manifest.json'] + [p['name'] for p in pieces]:
            run(['colab', 'upload', '-s', args.session, str(out / name), remote + '/' + name])
            print('UPLOADED', name, flush=True)
        install = Path(directory) / 'install.py'
        install.write_text('from pathlib import Path\nimport gzip,hashlib,json,shutil,subprocess\n'
            f'root=Path({remote!r})\n'
            "m=json.loads((root/'manifest.json').read_text())\n"
            "with (root/'rclone.gz').open('wb') as target:\n"
            " for part in m['chunks']:\n"
            "  data=(root/part['name']).read_bytes()\n"
            "  if len(data)!=part['bytes'] or hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('Chunk integrity failure')\n"
            '  target.write(data)\n'
            "with (root/'rclone.gz').open('rb') as stream:\n"
            " if hashlib.file_digest(stream,'sha256').hexdigest()!=m['gzip_sha256']:raise ValueError('Gzip integrity failure')\n"
            "temporary=root/'rclone.installing'\n"
            "with gzip.open(root/'rclone.gz','rb') as source,temporary.open('wb') as target:shutil.copyfileobj(source,target,1024*1024)\n"
            "with temporary.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()\n"
            "if temporary.stat().st_size!=m['binary_bytes'] or actual!=m['binary_sha256']:raise ValueError('Binary integrity failure')\n"
            "binary=root/'rclone'\n"
            "if binary.exists():\n"
            " with binary.open('rb') as stream:existing=hashlib.file_digest(stream,'sha256').hexdigest()\n"
            " if existing!=actual:raise ValueError('Existing binary changed; no overwrite')\n"
            "temporary.chmod(0o755);temporary.replace(binary)\n"
            "version=subprocess.check_output([str(binary),'version'],text=True,timeout=30)\n"
            "result={'binary':str(binary),'sha256':actual,'bytes':binary.stat().st_size,'mode':oct(binary.stat().st_mode&0o777),'version':version}\n"
            "(root/'installed.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))\n")
        observed = run(['colab', 'exec', '-s', args.session, '-f', str(install), '--timeout', '60'])
        (out / f'remote_installation_{args.session}.log').write_text(observed)


if __name__ == '__main__':
    main()
