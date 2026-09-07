"""Remote read-only Drive cache fetch; caller stages access-only private config.

No OAuth refresh, mount, or Drive mutations. Credential is read once and removed;
caller must install a cleanup watchdog before upload for pre-launch failures.
"""
import argparse
import configparser
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time

MANIFEST_SHA = 'a6f63f70f968d07d2071196b29129e0e2216d339d640ee88bced87446b99844e'
METADATA_SHA = '424229412fd396be1af4dd1e6862a639d279568be14aa9d4b3659794e646b208'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned_plan(manifest, metadata):
    if digest(manifest) != MANIFEST_SHA or digest(metadata) != METADATA_SHA:
        raise ValueError('pinned_metadata_mismatch')
    spec = json.loads(manifest.read_text())
    rows = json.loads(metadata.read_text())
    plan = []
    seen = set()
    for archive in spec['archives']:
        name = archive['name']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in seen or name in ('.', '..'):
            raise ValueError('invalid_archive_name')
        seen.add(name)
        matches = [r for r in rows if r.get('Name') == name and r.get('Path') == name and not r.get('IsDir')]
        if len(matches) != 1:
            raise ValueError('archive_identity_not_unique')
        row = matches[0]
        if row['Size'] != archive['bytes'] or not re.fullmatch(r'[A-Za-z0-9_-]+', row['ID']):
            raise ValueError('archive_identity_mismatch')
        plan.append(dict(archive, id=row['ID']))
    return plan


def load_access(path):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('credential_symlink')
    if stat.S_IMODE(path.stat().st_mode) != 0o600 or stat.S_IMODE(path.parent.stat().st_mode) != 0o700:
        raise ValueError('credential_permissions')
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(path)
        token = json.loads(parser['cache']['token'])
        if set(token) - {'access_token', 'token_type', 'expiry'}:
            raise ValueError('only_access_token_allowed')
        expiry = datetime.datetime.fromisoformat(token['expiry'].replace('Z', '+00:00'))
        if expiry.tzinfo is None or expiry <= datetime.datetime.now(datetime.timezone.utc):
            raise ValueError('access_expired')
        if not isinstance(token['access_token'], str) or not token['access_token']:
            raise ValueError('access_missing')
        return token['access_token']
    finally:
        path.unlink(missing_ok=True)


def valid_existing(path, archive):
    return path.is_file() and not path.is_symlink() and path.stat().st_size == archive['bytes'] and digest(path) == archive['sha256']


def fetch_one(session, archive, destination):
    import requests
    target = destination / archive['name']
    if target.is_symlink():
        raise ValueError('target_symlink')
    if valid_existing(target, archive):
        return 'verified_existing'
    # Exact ID and name come only from both pinned metadata documents.
    for attempt in range(3):
        fd, tempname = tempfile.mkstemp(prefix='.' + archive['name'] + '.', suffix='.partial', dir=destination)
        tmp = Path(tempname)
        error = 'transfer_failed'
        try:
            with os.fdopen(fd, 'wb') as stream:
                with session.get('https://www.googleapis.com/drive/v3/files/' + archive['id'],
                                 params={'alt': 'media'}, timeout=(10, 60), stream=True,
                                 allow_redirects=False) as response:
                    if response.status_code != 200:
                        error = 'http_' + str(response.status_code)
                        if response.status_code not in (429, 500, 502, 503, 504):
                            raise ValueError(error)
                        raise requests.ConnectionError('retryable_status')
                    sha = hashlib.sha256()
                    count = 0
                    last = time.monotonic()
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        count += len(chunk)
                        if count > archive['bytes']:
                            raise ValueError('archive_oversized')
                        stream.write(chunk)
                        sha.update(chunk)
                        if time.monotonic() - last >= 10:
                            print(json.dumps({'stage': 'downloading', 'name': archive['name'], 'bytes': count}), flush=True)
                            last = time.monotonic()
                    if count != archive['bytes'] or sha.hexdigest() != archive['sha256']:
                        raise ValueError('archive_integrity_mismatch')
                    stream.flush()
                    os.fsync(stream.fileno())
            os.replace(tmp, target)
            return 'downloaded_verified'
        except requests.Timeout:
            error = 'transport_timeout'
        except requests.RequestException:
            if error == 'transfer_failed':
                error = 'transport_failure'
        finally:
            tmp.unlink(missing_ok=True)
        if attempt == 2:
            raise RuntimeError(error)
        print(json.dumps({'stage': 'retry', 'name': archive['name'], 'error': error, 'attempt': attempt + 1}), flush=True)
        time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private-config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('/content/single19_drive_cache'))
    args = parser.parse_args()
    # Load then immediately remove private config; external watchdog covers before-start failures.
    token = load_access(args.private_config)
    plan = pinned_plan(args.manifest, args.metadata)
    output = args.output
    if output.is_symlink() or not str(output.resolve()).startswith('/content/single19_'):
        raise ValueError('output_must_be_local_content_single19')
    output.mkdir(parents=True, exist_ok=True)
    missing_bytes = sum(a['bytes'] for a in plan if not valid_existing(output / a['name'], a))
    if shutil.disk_usage(output).free < missing_bytes + 100_000_000:
        raise ValueError('insufficient_disk')
    import requests
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Authorization'] = 'Bearer ' + token
        for i, archive in enumerate(plan, 1):
            result = fetch_one(session, archive, output)
            print(json.dumps({'stage': 'archive_complete', 'index': i, 'total': len(plan), 'name': archive['name'], 'result': result}), flush=True)
    # Preserve the exact pinned manifest for existing restore.py.
    manifest_out = output / 'manifest.json'
    if manifest_out.is_symlink():
        raise ValueError('manifest_symlink')
    if args.manifest.resolve() != manifest_out.resolve():
        shutil.copyfile(args.manifest, manifest_out)
    result = {'complete': True, 'archives': len(plan), 'manifest_sha256': MANIFEST_SHA, 'metadata_sha256': METADATA_SHA, 'read_only_drive': True}
    (output / 'download_complete.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Never stringify arbitrary exceptions: URLs/headers may contain tokens.
        known = str(exc) if type(exc) in (ValueError, RuntimeError) else ''
        safe = known if re.fullmatch(r'[a-z_0-9]+', known) else type(exc).__name__
        print(json.dumps({'complete': False, 'error': safe}), flush=True)
        raise SystemExit(1)
