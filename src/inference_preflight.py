"""Fail-closed component discovery for the legacy README inference pipeline."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from .config import TARGET_COLUMNS


def expected_folds(root, config_name):
    candidates = []
    config = root / config_name
    if config.exists():
        count = json.loads(config.read_text())['folds']
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError('Invalid expected fold count')
        candidates.append(set(range(count)))
    path = root / 'folds.csv'
    if path.exists():
        values = pd.read_csv(path)['fold']
        if values.isna().any() or not (values >= 0).all() or not (values == values.astype(int)).all():
            raise ValueError('Invalid fold assignments')
        candidates.append(set(values.astype(int)))
    if not candidates or not candidates[0] or any(x != candidates[0] for x in candidates):
        raise ValueError('Missing or conflicting expected-fold metadata; cannot infer completeness from available weights')
    return sorted(candidates[0])


def preflight_components(directory, *, image_only=False):
    root = Path(directory)
    folds = expected_folds(root, 'training_config.json')
    checkpoints = [root / f'fold_{fold}.pt' for fold in folds]
    if set(root.glob('fold_*.pt')) != set(checkpoints):
        raise ValueError('Image checkpoints do not match expected folds')
    ensemble = (root / 'ensemble.json').exists() and not image_only
    calibration = root / ('ensemble.json' if ensemble else 'calibration.json')
    required = checkpoints + [calibration]
    cat_dirs = []
    if ensemble:
        cat_folds = expected_folds(root, 'catboost_training_config.json')
        cat_dirs = [root / 'catboost' / f'fold_{fold}' for fold in cat_folds]
        if set((root / 'catboost').glob('fold_*')) != set(cat_dirs):
            raise ValueError('CatBoost directories do not match expected folds')
        required += [root / 'catboost.json'] + [d / (label.removeprefix('OUTPUT:') + '.cbm') for d in cat_dirs for label in TARGET_COLUMNS]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Required inference component missing: {path}')
    # Optional explicit public artifact manifest: relative paths -> SHA256.
    manifest = root / 'inference_manifest.json'
    if manifest.exists():
        hashes = json.loads(manifest.read_text())['sha256']
        for path in required:
            key = path.relative_to(root).as_posix()
            if key not in hashes or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
                raise ValueError(f'Inference manifest hash mismatch or missing entry: {key}')
    return checkpoints, cat_dirs, calibration
