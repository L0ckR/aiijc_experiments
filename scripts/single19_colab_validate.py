"""Validate the actual immutable upload bundle, including fold separation."""
import hashlib
import io
import json
import tarfile
from pathlib import Path
import pandas as pd


def main():
    root = Path('outputs/single19_colab_aug')
    metadata = json.loads((root / 'chunks.json').read_text())
    whole = hashlib.sha256()
    for part in metadata['chunks']:
        data = (root / part['name']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == part['sha256']
        whole.update(data)
    assert whole.hexdigest() == metadata['sha256']
    with tarfile.open(root / 'bundle.tar.gz') as archive:
        manifest = json.load(archive.extractfile('bundle_manifest.json'))
        for name, digest in manifest['sha256'].items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert hashlib.file_digest(archive.extractfile(name), 'sha256').hexdigest() == digest, name
        labels = pd.read_csv(archive.extractfile('data/AIC_data/train.csv'), dtype={'item_id': str})
        folds = pd.read_csv(archive.extractfile('models/folds.csv'), dtype={'item_id': str}).set_index('item_id').loc[labels.item_id, 'fold']
        train = set(folds[folds != 0].index)
        valid = set(folds[folds == 0].index)
        assert not train.intersection(valid) and len(train) == 5961 and len(valid) == 3003
        ranges = json.load(archive.extractfile('png_ranges.json'))
        assert len(ranges) == 8964 and {r['id'] for r in ranges} == train | valid
        assert 'src/normal_reflection.py' in archive.getnames()
        assert all('full_refit' not in name and 'result/' not in name for name in archive.getnames())
    print('PASS chunks, file hashes, paths, train/eval split, image coverage, augmentation inclusion, no full-refit artifacts')


if __name__ == '__main__':
    main()
