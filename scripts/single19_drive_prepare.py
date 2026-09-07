"""Create immutable, hash-verified training shards for the user's Drive cache."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/single19_drive_cache')
    parser.add_argument('--free-bytes', type=int, required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    ranges = json.loads(Path('outputs/single19_colab_aug/png_ranges.json').read_text())
    bundle = Path('outputs/single19_colab_aug/bundle.tar.gz')
    expected = sum(row['size'] + 1536 for row in ranges) + bundle.stat().st_size + 1024 * 1024
    if expected + 128 * 1024 * 1024 > args.free_bytes:
        raise ValueError('Cache would leave less than 128 MiB free in Drive')
    archives = []
    for shard, start in enumerate(range(0, len(ranges), 512)):
        rows = ranges[start:start + 512]
        path = output / f'train_pngs_{shard:03d}.tar'
        with tarfile.open(path, 'w', format=tarfile.USTAR_FORMAT) as archive:
            for entry in rows:
                source = Path('data/AIC_data/train') / (entry['id'] + '.png')
                if source.stat().st_size != entry['size'] or sha256(source) != entry['sha256']:
                    raise ValueError('Original PNG verification failed: ' + entry['id'])
                info = tarfile.TarInfo('images/' + source.name)
                info.size = source.stat().st_size
                info.mode = 0o644
                with source.open('rb') as stream:
                    archive.addfile(info, stream)
        archives.append({'name': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size,
                         'kind': 'train_pngs', 'rows': len(rows)})
        print('SHARD', path.name, path.stat().st_size, flush=True)
    destination = output / 'training_code_bundle.tar.gz'
    shutil.copyfile(bundle, destination)
    archives.append({'name': destination.name, 'sha256': sha256(destination), 'bytes': destination.stat().st_size,
                     'kind': 'code_bundle'})
    manifest = {'version': 1, 'rows': len(ranges), 'archives': archives,
                'source': 'Organizer training PNGs; SHA256 matched to local source TAR manifest.',
                'source_head': 'models_siglip2_so400m_bce/fold_0.pt',
                'training_folds': [1, 2], 'validation_fold': 0,
                'note': 'Cache only; no full-refit weights, OAuth material, or test labels.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    size = sum(p.stat().st_size for p in output.iterdir())
    if size + 128 * 1024 * 1024 > args.free_bytes:
        raise ValueError('Actual cache exceeds reserved free-space budget')
    print(json.dumps({'output': str(output), 'bytes': size, 'archives': len(archives),
                      'expected_remaining_drive_bytes': args.free_bytes - size}), flush=True)


if __name__ == '__main__':
    main()
