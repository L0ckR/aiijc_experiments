"""Fail-closed component discovery for the legacy README inference pipeline."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import torch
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
        frame = pd.read_csv(path, dtype={'item_id': str})
        if 'fold' not in frame or len(frame)==0:
            raise ValueError('Missing fold assignments')
        if 'item_id' in frame and (frame.item_id.isna().any() or not frame.item_id.is_unique):
            raise ValueError('Invalid fold item_id coverage')
        values = frame['fold']
        if values.isna().any() or not (values >= 0).all() or not (values == values.astype(int)).all():
            raise ValueError('Invalid fold assignments')
        candidates.append(set(values.astype(int)))
    if not candidates or not candidates[0] or any(x != candidates[0] for x in candidates):
        raise ValueError('Missing or conflicting expected-fold metadata; cannot infer completeness from available weights')
    return sorted(candidates[0])


def preflight_components(directory, *, image_only=False, include_checkpoint_metadata=False):
    root = Path(directory)
    folds = expected_folds(root, 'training_config.json')
    checkpoints = [root / f'fold_{fold}.pt' for fold in folds]
    if set(root.glob('fold_*.pt')) != set(checkpoints):
        raise ValueError('Image checkpoints do not match expected folds')
    has_ensemble = (root / 'ensemble.json').exists()
    has_catboost = any(((root / 'catboost.json').exists(),
                        (root / 'catboost_training_config.json').exists(),
                        (root / 'catboost').exists()))
    if has_catboost and not has_ensemble and not image_only:
        raise ValueError('CatBoost metadata requires ensemble.json; use --image-only to ignore it explicitly')
    ensemble = has_ensemble and not image_only
    calibration = root / ('ensemble.json' if ensemble else 'calibration.json')
    required = checkpoints + [calibration]
    if (root / 'training_config.json').exists():
        required.append(root / 'training_config.json')
    if (root / 'folds.csv').exists():
        required.append(root / 'folds.csv')
    checkpoint_metadata = []
    for fold,path in zip(folds,checkpoints):
        if not path.is_file():
            raise FileNotFoundError(f'Required inference component missing: {path}')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if not isinstance(saved, dict) or saved.get('fold') != fold or saved.get('columns') != TARGET_COLUMNS:
            raise ValueError(f'Checkpoint fold/label metadata mismatch: {path}')
        checkpoint_metadata.append({key: saved[key] for key in ('normal_flip_mode', 'oof_tta_mode', 'precision_contract') if key in saved})
        del saved
    cat_dirs = []
    if ensemble:
        cat_folds = expected_folds(root, 'catboost_training_config.json')
        cat_dirs = [root / 'catboost' / f'fold_{fold}' for fold in cat_folds]
        if set((root / 'catboost').glob('fold_*')) != set(cat_dirs):
            raise ValueError('CatBoost directories do not match expected folds')
        required += [root / 'catboost.json'] + [d / (label.removeprefix('OUTPUT:') + '.cbm') for d in cat_dirs for label in TARGET_COLUMNS]
        # Historical bundles declare fold coverage through folds.csv. A separate
        # training config is optional, but is required/hashed when present.
        if (root / 'catboost_training_config.json').exists():
            required.append(root / 'catboost_training_config.json')
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Required inference component missing: {path}')
    # Optional explicit public artifact manifest: relative paths -> SHA256.
    manifest = root / 'inference_manifest.json'
    if manifest.exists():
        hashes = json.loads(manifest.read_text())['sha256']
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError('Inference manifest sha256 must be a non-empty mapping')
        for key, expected in hashes.items():
            relative = Path(key)
            if relative.is_absolute() or '..' in relative.parts or len(expected) != 64:
                raise ValueError(f'Invalid inference manifest entry: {key}')
            path = root / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Inference manifest hash mismatch or missing entry: {key}')
        for path in required:
            key = path.relative_to(root).as_posix()
            if key not in hashes:
                raise ValueError(f'Inference manifest hash mismatch or missing entry: {key}')
    result = (checkpoints, cat_dirs, calibration)
    return (*result, checkpoint_metadata) if include_checkpoint_metadata else result
