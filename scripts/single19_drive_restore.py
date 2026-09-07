"""Restore verified project archives from an already mounted Drive to local disk.

Never mounts Drive, reads credentials, authenticates, or downloads weights.
"""
import argparse
import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_relative(name):
    path = Path(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('Unsafe archive path')
    return path


def extract_checked(archive_path, output, kind):
    with tarfile.open(archive_path, 'r:*') as archive:
        for member in archive:
            relative = checked_relative(member.name)
            if not (member.isdir() or member.isfile()):
                raise ValueError('Archive links or special files are prohibited')
            if kind == 'train_pngs' and not (relative.parts[0] == 'images' and
                    (member.isdir() or (len(relative.parts) == 2 and relative.suffix == '.png'))):
                raise ValueError('PNG shard contains a non-image member')
            destination = output / relative
            if any(p.is_symlink() for p in [destination, *destination.parents]):
                raise ValueError('Extraction destination contains a symlink')
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open('wb') as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def restore(cache, output, verify_only=False, resume=False):
    cache = Path(cache)
    manifest_path = cache / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    archives = manifest['archives']
    if not archives or len({a['name'] for a in archives}) != len(archives):
        raise ValueError('Empty or duplicate archive manifest')
    if sum(a['kind'] == 'code_bundle' for a in archives) != 1:
        raise ValueError('Require exactly one code bundle')
    if not any(a['kind'] == 'train_pngs' for a in archives):
        raise ValueError('Require PNG shards')
    for record in archives:
        relative = checked_relative(record['name'])
        if len(relative.parts) != 1 or record['kind'] not in ('train_pngs', 'code_bundle'):
            raise ValueError('Invalid archive entry')
        path = cache / relative
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError('Drive archive size/hash mismatch: ' + record['name'])
        print('VERIFIED', record['name'], flush=True)
    if verify_only:
        return {'verified_archives': len(archives)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    if (output / 'job.pid').exists():
        raise ValueError('Restore must not modify a dispatched job')
    for record in sorted(archives, key=lambda a: a['kind'] != 'code_bundle'):
        extract_checked(cache / record['name'], output, record['kind'])
        print('RESTORED', record['name'], flush=True)
    bundle = json.loads((output / 'bundle_manifest.json').read_text())
    for name, digest in bundle['sha256'].items():
        relative = checked_relative(name)
        if sha256(output / relative) != digest:
            raise ValueError('Restored code/data file hash mismatch: ' + name)
    ranges = json.loads((output / 'png_ranges.json').read_text())
    if len({r['id'] for r in ranges}) != len(ranges):
        raise ValueError('Duplicate expected image IDs')
    for record in ranges:
        relative = checked_relative(record['id'] + '.png')
        if len(relative.parts) != 1 or sha256(output / 'images' / relative) != record['sha256']:
            raise ValueError('Restored image hash mismatch')
    (output / 'images_complete.json').write_text(json.dumps({'rows': len(ranges), 'all_sha256_verified': True}))
    result = {'complete': True, 'rows': len(ranges), 'archives': len(archives),
              'drive_manifest_sha256': sha256(manifest_path), 'time': time.time()}
    (output / 'drive_restore_complete.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='/content/drive/MyDrive/ai_challenge_main_stage/cache_v1')
    parser.add_argument('--output', default='/content/single19_restored')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if output.parent != Path('/content') or not output.name.startswith('single19_'):
        raise ValueError('Use a dedicated /content/single19_* local output directory')
    print(json.dumps(restore(args.cache, output, args.verify_only, args.resume)), flush=True)


if __name__ == '__main__':
    main()
