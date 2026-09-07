"""Prepare a compact fold-zero fine-tune bundle; no cloud mutation."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch


def main():
    out = Path('outputs/single19_colab_aug')
    out.mkdir(parents=True, exist_ok=False)
    head = Path('models_siglip2_so400m_bce/fold_0.pt')
    saved = torch.load(head, map_location='cpu', weights_only=False)
    if saved['fold'] != 0 or saved.get('full_refit', False):
        raise ValueError('Need existing fold-zero-only frozen head')
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str})
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[labels.item_id, 'fold']
    if not labels.item_id.is_unique or len(labels) != 8964 or int((folds == 0).sum()) != 3003:
        raise ValueError('Unexpected label/fold coverage')
    wanted = set(labels.item_id)
    ranges = [r for r in json.loads(Path('outputs/full_refit/siglip/png_ranges.json').read_text()) if r['id'] in wanted]
    if len(ranges) != len(wanted) or {r['id'] for r in ranges} != wanted:
        raise ValueError('PNG ranges mismatch')
    (out / 'png_ranges.json').write_text(json.dumps(ranges))
    files = sorted(Path('src').glob('*.py')) + [Path('scripts') / p for p in (
        'finetune_dinov2.py', 'train.py', 'download_refit_pngs.py', 'single19_colab_runner.py', 'single19_colab_probe.py')]
    files += [head, Path(saved['cache']) / 'config.json', Path('models/folds.csv')]
    files += [Path('data/AIC_data') / p for p in ('train.csv', 'train_features.csv', 'train_topology.csv', 'train_stat_v1.csv')]
    hashes = {}
    for path in files:
        with path.open('rb') as stream:
            hashes[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    hashes['png_ranges.json'] = hashlib.sha256((out / 'png_ranges.json').read_bytes()).hexdigest()
    manifest = {'sha256': hashes, 'training_folds': [1, 2], 'validation_fold': 0,
                'training_rows': 5961, 'validation_rows': 3003, 'source_head': str(head),
                'normal_flip': True, 'loss': 'metric', 'full_refit': False,
                'note': 'No trained full-refit parameters or all-row-normalized geometry used.'}
    (out / 'bundle_manifest.json').write_text(json.dumps(manifest, indent=2))
    with tarfile.open(out / 'bundle.tar.gz', 'w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path))
        for name in ('png_ranges.json', 'bundle_manifest.json'):
            archive.add(out / name, arcname=name)
    chunks = []
    with (out / 'bundle.tar.gz').open('rb') as stream:
        while data := stream.read(4 * 1024 * 1024):
            name = f'bundle.part.{len(chunks):03d}'
            (out / name).write_bytes(data)
            chunks.append({'name': name, 'sha256': hashlib.sha256(data).hexdigest()})
    with (out / 'bundle.tar.gz').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    (out / 'chunks.json').write_text(json.dumps({'chunks': chunks, 'sha256': digest}))
    print(json.dumps({'output': str(out), 'chunks': len(chunks), 'archive_bytes': (out / 'bundle.tar.gz').stat().st_size,
                      'png_bytes': sum(r['size'] for r in ranges), 'rows': len(ranges)}), flush=True)


if __name__ == '__main__':
    main()
