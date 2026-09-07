#!/usr/bin/env python3
"""Read-only independent audit for the completed surface OOF/full-refit artifact.

This deliberately never loads the 6x2304 SigLIP cache and never fits a model.
It verifies the final merged NPZ, inherited base probability bit identity, fold
training-ID complements, and the saved train-only 40-feature scalers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


REPORT = Path('experiments/ensembles/reports/20260908_new_signal_oof_refit_r01')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_ids(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    assert values.ndim == 1
    cast = values.astype(str)
    assert len(cast) == len(set(cast.tolist()))
    return cast


def positions(source_ids: np.ndarray, requested_ids: np.ndarray) -> np.ndarray:
    source = canonical_ids(source_ids)
    requested = canonical_ids(requested_ids)
    index = pd.Index(source).get_indexer(requested)
    assert (index >= 0).all(), 'missing ID during alignment'
    return index


def require_unicode_ids(archive: Any, key: str) -> np.ndarray:
    """Read a final-artifact ID without pickle and reject object serialization."""
    values = archive[key]
    assert values.dtype.kind in {'U', 'S'}, (key, values.dtype)
    return canonical_ids(values)


def check_bitexact(name: str, left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    assert left.shape == right.shape, (name, left.shape, right.shape)
    equal = bool(np.array_equal(left, right))
    assert equal, name
    return {'name': name, 'shape': list(left.shape), 'bit_exact': equal}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--verify-input-bytes', action='store_true',
                        help='Also hash every pinned input (can reread the large visual cache).')
    args = parser.parse_args()
    report = args.report
    config_path = report / 'config.json'
    results_path = report / 'results.json'
    predictions_path = report / 'predictions.npz'
    assert config_path.exists() and results_path.exists() and predictions_path.exists(), 'run is not complete'

    cfg = json.loads(config_path.read_text())
    result = json.loads(results_path.read_text())
    assert cfg['mode'] == result['mode'] == 'surface'
    assert result['status'] == 'completed' and result['full_refit'] is True
    assert cfg['epochs'] == result['epochs'] == 6
    assert cfg['scheduler_t_max'] == result['scheduler_t_max'] == 8
    assert cfg['seeds'] == [42, 43]
    assert result['source_sha256']['config'] == sha256(config_path)
    assert result['source_sha256']['runner'] == cfg['runner_sha256']
    assert result['source_sha256']['runner'] == sha256(Path(cfg['runner']))
    assert result['source_sha256']['config'] == sha256(config_path)
    assert result['predictions_sha256'] == sha256(predictions_path)
    assert result['source_sha256'] | {}  # nonempty source record
    assert result['source_sha256'].items() >= cfg['input_sha256'].items()

    # The final merged archive must be pickle-free/canonical. The completed r02
    # surface producer predates canonical-ID serialization: it is hash-pinned and
    # trusted locally, so pickle is used only to read its string metadata.
    merged = np.load(predictions_path, allow_pickle=False)
    surface_archive = np.load(cfg['surface'], allow_pickle=True)
    merged_ids = require_unicode_ids(merged, 'item_id')
    merged_test_ids = require_unicode_ids(merged, 'test_item_id')
    assert all(isinstance(item, str) for item in surface_archive['item_id'])
    surface_ids = canonical_ids(surface_archive['item_id'])
    assert surface_archive['features'].dtype == np.float32
    assert surface_archive['features'].shape == (9633, 40)
    assert np.isfinite(surface_archive['features']).all()

    geometry = np.load(cfg['train_geometry'], allow_pickle=False)
    train_ids = require_unicode_ids(geometry, 'item_id')
    csv_test_ids = pd.read_csv(cfg['test_ids'], usecols=['item_id'], dtype=str).item_id.to_numpy(dtype=str)
    assert len(train_ids) == 8964 and len(csv_test_ids) == 669
    assert np.array_equal(merged_ids, train_ids)
    assert np.array_equal(merged_test_ids, csv_test_ids)
    all_ids = np.r_[train_ids, csv_test_ids]
    assert np.array_equal(surface_ids[positions(surface_ids, all_ids)], all_ids)

    folds = pd.read_csv(cfg['folds'], dtype={'item_id': str}).set_index('item_id')
    fold = folds.loc[train_ids, 'fold'].to_numpy(np.int8)
    assert np.array_equal(merged['fold'], fold)

    # Legacy base has object-dtype test IDs. Do not deserialize those IDs: probability
    # arrays and Unicode train IDs remain readable with allow_pickle=False.
    base = np.load(cfg['base_predictions'], allow_pickle=False)
    base_checks: list[dict[str, Any]] = []
    for key in ('item_id', 'fold', 'zero_oof_42', 'zero_oof_43', 'paqa_oof',
                'paqa_test', 'zero_test_42', 'zero_test_43'):
        assert key in merged.files and key in base.files, key
        base_checks.append(check_bitexact('inherited_' + key, merged[key], base[key]))
    assert np.array_equal(canonical_ids(base['item_id']), train_ids)

    expected_surface_keys = {'surface_oof_42', 'surface_oof_43', 'surface_test_42', 'surface_test_43'}
    assert expected_surface_keys <= set(merged.files)
    for key in expected_surface_keys:
        value = merged[key]
        expected_rows = 8964 if '_oof_' in key else 669
        assert value.shape == (expected_rows, 11), (key, value.shape)
        assert value.dtype == np.float32 and np.isfinite(value).all()
        assert ((value >= 0) & (value <= 1)).all()

    base_result = json.loads(Path(cfg['base_results']).read_text())
    assert base_result['predictions_sha256'] == sha256(Path(cfg['base_predictions']))
    assert sha256(Path(cfg['base_results'])) == cfg['input_sha256'][cfg['base_results']]
    assert sha256(Path(cfg['base_predictions'])) == cfg['input_sha256'][cfg['base_predictions']]

    # Check recorded inherited inputs without rereading the large visual cache by default.
    source_record_matches_config = all(result['source_sha256'].get(path) == expected
                                       for path, expected in cfg['input_sha256'].items())
    assert source_record_matches_config
    if args.verify_input_bytes:
        for path, expected in cfg['input_sha256'].items():
            assert sha256(Path(path)) == expected, path

    # Surface checkpoints: three complements and one full train set for both seeds.
    records = [item for item in result['runs'] if item.get('arm') == 'surface']
    assert len(records) == 8
    seen: set[tuple[str, int]] = set()
    checkpoint_checks: list[dict[str, Any]] = []
    surface_matrix = surface_archive['features'][positions(surface_ids, all_ids)]
    for record in records:
        outer, seed = record['fold'], int(record['seed'])
        assert (outer, seed) not in seen
        seen.add((outer, seed))
        checkpoint = Path(record['checkpoint'])
        assert checkpoint.exists() and sha256(checkpoint) == record['checkpoint_sha256']
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['arm'] == 'surface' and int(state['seed']) == seed
        assert state['epochs'] == 6 and state['scheduler_t_max'] == 8
        assert state['config'] == cfg
        fit = np.arange(8964) if outer == 'full' else np.flatnonzero(fold != int(outer))
        held = np.arange(8964, 9633) if outer == 'full' else np.flatnonzero(fold == int(outer))
        saved_ids = canonical_ids(np.asarray(state['training_ids']))
        assert np.array_equal(saved_ids, train_ids[fit])
        if outer != 'full':
            assert not set(saved_ids.tolist()) & set(train_ids[held].tolist())
        expected_mean = surface_matrix[fit].mean(0, dtype=np.float64)
        expected_std = np.maximum(surface_matrix[fit].std(0, dtype=np.float64), 1e-6)
        assert np.array_equal(state['surface_mean'], expected_mean)
        assert np.array_equal(state['surface_std'], expected_std)
        checkpoint_checks.append({
            'fold': outer, 'seed': seed, 'training_rows': int(len(fit)),
            'held_or_test_rows': int(len(held)), 'training_ids_exact': True,
            'held_excluded': None if outer == 'full' else True,
            'surface_scaler_train_only_exact': True,
            'checkpoint_sha256_exact': True,
        })
    assert seen == {(outer, seed) for outer in (0, 1, 2, 'full') for seed in (42, 43)}

    replay = result['known_replay']
    assert set(replay) == {'zero_42', 'zero_43', 'surface_42', 'surface_43', 'paqa_max_abs'}
    assert all(float(value) <= 1e-6 for value in replay.values())

    payload = {
        'status': 'PASS',
        'read_only': True,
        'no_model_fit': True,
        'no_visual_cache_loaded': True,
        'final_merged_predictions_allow_pickle_false': True,
        'final_surface_ids_allow_pickle_false': False,
        'legacy_surface_id_exception': 'The completed hash-pinned r02 surface cache stores item_id as object dtype; trusted local allow_pickle=True is used only for its all-string metadata. Its numeric feature matrix is unchanged.',
        'rows': 8964,
        'test_rows': 669,
        'inherited_probability_arrays_bit_exact': base_checks,
        'legacy_base_test_id_exception': 'Base archive test_item_id is object dtype and intentionally was not deserialized; final archive test_item_id is canonical Unicode and was verified without pickle.',
        'surface_checkpoint_checks': checkpoint_checks,
        'known_replay': replay,
        'input_hashes_recorded_match_config': source_record_matches_config,
        'input_bytes_rehashed': bool(args.verify_input_bytes),
        'audit_source_sha256': sha256(Path(__file__)),
    }
    (report / 'INDEPENDENT_AUDIT.json').write_text(json.dumps(payload, indent=2) + '\n')
    lines = [
        '# Independent surface OOF/full-refit audit', '',
        'PASS. This read-only audit did not fit models or load the large SigLIP visual cache.', '',
        f'- Final merged predictions load with `allow_pickle=False` and have canonical Unicode IDs. The hash-pinned legacy surface cache has object string IDs and is read only with trusted local pickle for alignment.',
        f'- Inherited numeric base arrays are bit-exact; the historical base `test_item_id` object field was not deserialized.',
        f'- All eight surface checkpoints have exact fold-complement/full training IDs and exact train-only surface scaler arrays.',
        f'- Historical replay maxima remain at most {max(map(float, replay.values())):.9g}.', '',
        '| Fold | Seed | Train rows | Held/test rows | IDs | Scaler |',
        '|---|---:|---:|---:|---|---|',
    ]
    for check in checkpoint_checks:
        lines.append(f"| {check['fold']} | {check['seed']} | {check['training_rows']} | {check['held_or_test_rows']} | exact | train-only exact |")
    (report / 'INDEPENDENT_AUDIT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
