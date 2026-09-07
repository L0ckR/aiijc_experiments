"""Copy the approved mounted cache once, then restore and verify on local disk."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


MANIFEST_SHA = 'a6f63f70f968d07d2071196b29129e0e2216d339d640ee88bced87446b99844e'
RESTORE_SHA = 'b4be584e59f9234d77f8f5b221720ec1eb0444a569f6186b3fa05f253b0cb678'


def checked_name(name):
    if not name or Path(name).name != name or name in ('.', '..') or '\\' in name:
        raise ValueError('Unsafe cache filename')
    return name


def stage(source, destination):
    source, destination = Path(source), Path(destination)
    manifest_bytes = (source / 'manifest.json').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
        raise ValueError('Mounted manifest differs from locally verified cache')
    manifest = json.loads(manifest_bytes)
    for record in manifest['archives']:
        checked_name(record['name'])
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'manifest.json').write_bytes(manifest_bytes)
    for record in manifest['archives']:
        name = record['name']
        target = destination / name
        temporary = destination / (name + '.partial')
        digest = hashlib.sha256()
        with (source / name).open('rb') as reader, temporary.open('xb') as writer:
            while chunk := reader.read(4 * 1024 * 1024):
                digest.update(chunk)
                writer.write(chunk)
        if temporary.stat().st_size != record['bytes'] or digest.hexdigest() != record['sha256']:
            raise ValueError('Mounted archive verification failed: ' + name)
        temporary.replace(target)
        print('COPIED_VERIFIED', name, flush=True)
    restore_bytes = (source / 'restore.py').read_bytes()
    if hashlib.sha256(restore_bytes).hexdigest() != RESTORE_SHA:
        raise ValueError('Restore script integrity failure')
    (destination / 'restore.py').write_bytes(restore_bytes)
    return destination / 'restore.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mount', default='/content/drive_cache')
    parser.add_argument('--cache', default='/content/single19_cache_archives')
    parser.add_argument('--output', default='/content/single19_aug')
    args = parser.parse_args()
    if not os.path.ismount(args.mount):
        raise RuntimeError('Expected an actual Drive mount')
    if shutil.disk_usage('/content').free < 9_000_000_000:
        raise RuntimeError('Insufficient local space for cache and extracted images')
    script = stage(args.mount, args.cache)
    subprocess.run([sys.executable, str(script), '--cache', args.cache,
                    '--output', args.output], check=True)
    print('DRIVE_LOCAL_RESTORE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
