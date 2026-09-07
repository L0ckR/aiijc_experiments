"""Label-free train/TTA reflection parity on real organizer normal maps."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from src.data import IMAGENET_MEAN, IMAGENET_STD, split_six_views, flip_normalized_normal_maps
from src.normal_reflection import RandomForegroundNormalFlip


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    out = Path(config['output'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'results.json').exists():
        raise FileExistsError('Use a fresh reflection audit report')
    for path, expected in config['input_sha256'].items():
        assert sha(path) == expected, path
    manifest = json.loads(Path(config['manifest']).read_text())
    ids = manifest['parts']['train']['ids'][:config['rows']]
    assert len(ids) == len(set(ids)) == config['rows']
    resize = v2.Compose([v2.ToImage(), v2.Resize((config['size'], config['size']), antialias=True)])
    mean = torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
    rows = []
    started = time.monotonic()
    torch.set_num_threads(2)
    for item in ids:
        path = Path(config['image_root']) / (item + '.png')
        with Image.open(path) as image:
            raw = torch.stack([resize(view.convert('RGB')) for view in split_six_views(image)])
        normalized = (raw.float() / 255 - mean) / std
        expected_raw = torch.stack([RandomForegroundNormalFlip(1)(view) for view in raw])
        expected = (expected_raw.float() / 255 - mean) / std
        actual = flip_normalized_normal_maps(normalized, 'foreground')
        error = float((actual - expected).abs().max())
        assert error <= config['max_abs_tolerance'], (item, error)
        background = (raw.flip(-1) >= 245).all(dim=1)
        spatial_reference = normalized.flip(-1)
        new_changed = int(((actual[:, 0] != spatial_reference[:, 0]) & background).sum())
        legacy = flip_normalized_normal_maps(normalized.unsqueeze(0), 'legacy')[0]
        old_changed = int(((legacy[:, 0] != spatial_reference[:, 0]) & background).sum())
        assert new_changed == 0
        rows.append({'item_id': item, 'image_sha256': sha(path), 'max_abs_train_tta_error': error,
                     'background_pixels': int(background.sum()), 'foreground_background_changes': new_changed,
                     'legacy_background_changes': old_changed})
    for path, expected in config['input_sha256'].items():
        assert sha(path) == expected, path
    result = {'status': 'completed', 'labels_read': False, 'training_run': False,
              'rows': len(ids), 'views': 6 * len(ids), 'seconds': time.monotonic() - started,
              'max_abs_train_tta_error': max(row['max_abs_train_tta_error'] for row in rows),
              'new_background_changes': sum(row['foreground_background_changes'] for row in rows),
              'legacy_background_changes': sum(row['legacy_background_changes'] for row in rows),
              'measurements': rows, 'input_sha256': config['input_sha256'],
              'config_sha256': sha(args.config), 'runner_sha256': sha(__file__),
              'limitations': ['Correctness check only; no new F1 or leaderboard improvement measured.']}
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
