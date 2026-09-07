"""Replay the strong-complementarity r02 baseline with coupled and separate blocks.

No model is fitted here. The legacy branch must exactly reproduce its saved
baseline binaries. The separate branch uses the same saved fit/cal/held splits
but lets only the clean SigLIP+DINO tensor enter quality reconciliation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.block_calibration import apply_block_calibration, fit_block_calibration
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_calibration(labels: np.ndarray, calibration_probabilities: np.ndarray,
                       held_probabilities: np.ndarray) -> tuple[np.ndarray, dict]:
    """Byte-for-byte control-flow equivalent of r02's local cal() helper."""
    best = None
    for rule in ('product', 'max'):
        for alpha in np.linspace(0, 1, 21):
            adjusted = enforce_quality_consistency(calibration_probabilities, float(alpha), rule)
            thresholds = optimize_thresholds(labels, adjusted)
            record = (competition_score(labels, adjusted >= thresholds)['score'], float(alpha), rule, thresholds)
            if best is None or record[0] > best[0]:
                best = record
    assert best is not None
    _, alpha, rule, thresholds = best
    binary = (enforce_quality_consistency(held_probabilities, alpha, rule) >= thresholds).astype(np.int8)
    return binary, {'alpha': alpha, 'rule': rule, 'thresholds': thresholds.tolist()}


def canonical_ids(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values).astype(str)
    assert values.ndim == 1 and len(values) == len(set(values.tolist()))
    return values


def load_sources(config: dict, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    arrays, lineage = [], {}
    columns = [f'p_{target}' for target in TARGET_COLUMNS]
    for source in config['sources']:
        path = Path(source['path'])
        frame = pd.read_csv(path, dtype={'item_id': str}).set_index('item_id')
        assert frame.index.is_unique and frame.columns.tolist() == columns and set(frame.index) == set(ids), path
        raw = frame.loc[ids, columns].to_numpy(np.float64)
        assert raw.shape == (len(ids), 11) and np.isfinite(raw).all() and ((raw >= 0) & (raw <= 1)).all()
        arrays.append(raw)
        lineage[source['name']] = {'path': str(path), 'sha256': sha(path), 'rows': len(frame),
                                   'exact_canonical_order': bool(np.array_equal(frame.loc[ids].index.to_numpy(str), ids))}
    return np.stack(arrays, axis=2), lineage


def transition_counts(legacy: np.ndarray, separate: np.ndarray) -> dict:
    quality_legacy, quality_separate = legacy[:, -1], separate[:, -1]
    return {
        'quality_changed': int(np.count_nonzero(quality_legacy != quality_separate)),
        'quality_0_to_1': int(np.count_nonzero((quality_legacy == 0) & (quality_separate == 1))),
        'quality_1_to_0': int(np.count_nonzero((quality_legacy == 1) & (quality_separate == 0))),
        'nonquality_changed_cells': int(np.count_nonzero(legacy[:, :10] != separate[:, :10])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg['output'])
    assert not (out / 'results.json').exists(), 'fresh output required'
    for path, expected in cfg['input_sha256'].items():
        assert sha(path) == expected, path
    assert cfg['seeds'] == [42, 43]
    legacy_config = json.loads(Path(cfg['legacy_config']).read_text())
    legacy_result = json.loads(Path(cfg['legacy_results']).read_text())
    assert legacy_config['sources'] == cfg['sources']
    assert legacy_config['seeds'] == cfg['seeds']
    assert legacy_result['script_sha256'] == cfg['legacy_runner_sha256']
    assert sha(cfg['legacy_runner']) == cfg['legacy_runner_sha256']
    assert legacy_result['config_sha256'] == sha(cfg['legacy_config'])

    labels = pd.read_csv(cfg['labels'], dtype={'item_id': str}).set_index('item_id')
    ids = canonical_ids(labels.index.to_numpy())
    assert labels.index.is_unique and len(ids) == 8964
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    assert y.shape == (8964, 11) and np.isin(y, [0, 1]).all()
    p, lineage = load_sources(cfg, ids)

    old_predictions = np.load(cfg['legacy_predictions'], allow_pickle=False)
    old_splits = np.load(cfg['legacy_splits'], allow_pickle=False)
    assert np.array_equal(canonical_ids(old_predictions['item_id']), ids)
    assert np.array_equal(old_predictions['y'], y)
    assert old_predictions['item_id'].dtype.kind in {'U', 'S'}

    # r02 wrote stat-augmented defects, then overwrote only raw quality before
    # enforce_quality_consistency. This is the intentionally coupled control.
    defects = .45 * p[:, :10, 0] + .45 * p[:, :10, 1] + .10 * p[:, :10, 2]
    quality = .5 * p[:, :, 0] + .5 * p[:, :, 1]
    legacy_raw = np.column_stack([defects, quality[:, -1]])
    assert legacy_raw.shape == quality.shape == (len(ids), 11)
    assert np.isfinite(defects).all() and np.isfinite(quality).all()

    legacy_all = {seed: np.zeros_like(y, dtype=np.int8) for seed in cfg['seeds']}
    separate_all = {seed: np.zeros_like(y, dtype=np.int8) for seed in cfg['seeds']}
    partitions = []
    for outer in range(3):
        for seed in cfg['seeds']:
            fit = old_splits[f'o{outer}_s{seed}_fit']
            cal = old_splits[f'o{outer}_s{seed}_cal']
            held = old_splits[f'o{outer}_s{seed}_held']
            assert len(fit) + len(cal) + len(held) == len(ids)
            assert not set(fit) & set(cal) and not set(fit) & set(held) and not set(cal) & set(held)
            expected_fit = np.setdiff1d(np.arange(len(ids)), np.r_[cal, held])
            assert np.array_equal(np.sort(fit), expected_fit)

            legacy_binary, legacy_recipe = legacy_calibration(y[cal], legacy_raw[cal], legacy_raw[held])
            expected = old_predictions[f'baseline_best_s{seed}'][held]
            assert np.array_equal(legacy_binary, expected), (outer, seed, 'legacy binary mismatch')
            separate_recipe = fit_block_calibration(y[cal], quality[cal], defects[cal])
            separate_binary = apply_block_calibration(quality[held], defects[held], separate_recipe)
            # Thresholds are separable. Only quality is allowed to move when
            # stat is removed from reconciliation context.
            assert np.array_equal(legacy_binary[:, :10], separate_binary[:, :10])
            legacy_all[seed][held] = legacy_binary
            separate_all[seed][held] = separate_binary
            partitions.append({
                'outer': outer, 'seed': seed, 'fit_rows': int(len(fit)), 'cal_rows': int(len(cal)),
                'held_rows': int(len(held)), 'legacy_recipe': legacy_recipe,
                'separate_recipe': separate_recipe,
                'legacy_binary_exact_to_r02': True,
                'defect_binaries_exact_between_semantics': True,
                'quality_transition': transition_counts(legacy_binary, separate_binary),
                'legacy_components': competition_score(y[held], legacy_binary),
                'separate_components': competition_score(y[held], separate_binary),
            })

    pooled = []
    direct = []
    for seed in cfg['seeds']:
        legacy, separate = legacy_all[seed], separate_all[seed]
        existing3 = old_predictions[f'same_label_3source_s{seed}']
        existing7 = old_predictions[f'same_label_7source_s{seed}']
        # Existing candidate arrays are read only: this records their originally
        # matched contrast and their descriptive contrast to the corrected baseline.
        expected_direct = next(item['delta_7source_minus_3source']
                               for item in legacy_result['direct_7source_minus_3source']
                               if int(item['seed']) == seed)
        actual_direct = competition_score(y, existing7)['score'] - competition_score(y, existing3)['score']
        assert np.isclose(actual_direct, expected_direct, rtol=0, atol=1e-12), (seed, actual_direct, expected_direct)
        entry = {
            'seed': seed,
            'legacy_coupled_components': competition_score(y, legacy),
            'separate_block_components': competition_score(y, separate),
            'separate_minus_legacy_score': competition_score(y, separate)['score'] - competition_score(y, legacy)['score'],
            'quality_transition': transition_counts(legacy, separate),
            'existing_7source_minus_3source_score': actual_direct,
            'existing_7source_minus_separate_baseline_score_descriptive': competition_score(y, existing7)['score'] - competition_score(y, separate)['score'],
            'existing_3source_minus_separate_baseline_score_descriptive': competition_score(y, existing3)['score'] - competition_score(y, separate)['score'],
        }
        assert entry['quality_transition']['nonquality_changed_cells'] == 0
        pooled.append(entry)
        direct.append({'seed': seed, 'seven_minus_three': entry['existing_7source_minus_3source_score'],
                       'seven_minus_corrected_separate_baseline_descriptive': entry['existing_7source_minus_separate_baseline_score_descriptive']})

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'predictions.npz', item_id=ids, y=y,
                        legacy_coupled_s42=legacy_all[42], legacy_coupled_s43=legacy_all[43],
                        separate_blocks_s42=separate_all[42], separate_blocks_s43=separate_all[43])
    np.savez_compressed(out / 'splits.npz', **{name: old_splits[name] for name in old_splits.files})
    result = {
        'status': 'completed', 'rows': len(ids), 'seeds': cfg['seeds'],
        'legacy_r02_replay': 'exact baseline_best binaries on every saved held partition',
        'proper_baseline': 'quality tensor=.5 SigLIP+.5 DINO for all 11 columns through quality reconciliation; defect tensor=.45 SigLIP+.45 DINO+.10 stat for thresholding only',
        'source_lineage': lineage, 'pooled': pooled, 'partitions': partitions,
        'descriptive_existing_candidate_contrasts': direct,
        'input_sha256': {path: sha(path) for path in cfg['input_sha256']},
        'config_sha256': sha(args.config), 'runner_sha256': sha(__file__),
        'predictions_sha256': sha(out / 'predictions.npz'),
        'limitations': [
            'Same saved fit/cal/held partitions as r02, not the exact production fold0 calibration.',
            'The existing same-label 3/7-source candidate binaries are reused read-only; their contrasts to the separate baseline are descriptive counterfactuals, not new nested validation or a gain claim.',
            'No classifier, meta-model, or candidate probabilities were trained or changed.'
        ],
    }
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': 'completed', 'pooled': pooled}, indent=2))


if __name__ == '__main__':
    main()
