"""Companion ranged downloader with reusable connections and unique atomic files.

May coexist with download_refit_pngs.py: every published destination has passed
the same organizer PNG SHA-256, and temporary filenames cannot collide.
"""
import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = 'https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar'


def verified_payload(response, entry):
    response.raise_for_status()
    start, size = entry['offset'], entry['size']
    expected = f'bytes {start}-{start + size - 1}/'
    if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(expected):
        raise ValueError('Server did not honor exact PNG range')
    data = response.raw.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError('PNG size or SHA-256 mismatch')
    return data


def publish_verified(destination, data):
    """Atomically publish using a private temporary file, including concurrent writers."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.', suffix='.part', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/content/single19_aug')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError('Use 1..32 download workers')
    root = Path(args.root)
    out = root / 'images'
    out.mkdir(exist_ok=True)
    entries = json.loads((root / 'png_ranges.json').read_text())
    local = threading.local()

    def fetch(entry):
        item_id = entry['id']
        if not item_id or Path(item_id).name != item_id:
            raise ValueError('Invalid PNG identifier')
        destination = out / (item_id + '.png')
        if not hasattr(local, 'session'):
            local.session = requests.Session()
        for attempt in range(5):
            if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == entry['sha256']:
                return
            try:
                start, size = entry['offset'], entry['size']
                with local.session.get(URL, headers={'Range': f'bytes={start}-{start + size - 1}'}, timeout=(15, 60), stream=True) as response:
                    data = verified_payload(response, entry)
                publish_verified(destination, data)
                return
            except (requests.RequestException, ValueError, OSError):
                if attempt == 4:
                    raise
                time.sleep(min(2 ** attempt, 8))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, _ in enumerate(pool.map(fetch, entries), 1):
            if number % 500 == 0:
                print(json.dumps({'verified_rows': number, 'total': len(entries), 'seconds': time.monotonic() - started}), flush=True)
    (root / 'fast_pngs_complete.json').write_text(json.dumps({'rows': len(entries), 'all_sha256_verified': True, 'seconds': time.monotonic() - started}))
    print('FAST_PNGS_COMPLETE', len(entries), flush=True)


if __name__ == '__main__':
    main()
