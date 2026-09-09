"""Descriptive outer-held error overlap; oracle repairs are not predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import SOURCES, ids_sha256, load_predictions, sha256, validate_plan


def error_partition(y, stack, votes):
    """Partition fixed stack errors by number of correct source decisions."""
    assert y.shape == stack.shape == votes.shape[:2]
    assert np.isin(y, [0, 1]).all() and np.isin(stack, [0, 1]).all()
    assert np.isin(votes, [0, 1]).all() and votes.shape[2] == 7
    correct = (votes == y[:, :, None]).sum(axis=2)
    wrong = stack != y
    rows = []
    for j, name in enumerate(TARGET_COLUMNS):
        fp = wrong[:, j] & (y[:, j] == 0)
        fn = wrong[:, j] & (y[:, j] == 1)
        hist = np.bincount(correct[wrong[:, j], j], minlength=8)
        assert hist.sum() == fp.sum() + fn.sum()
        rows.append({
            'target': name, 'support': int(y[:, j].sum()),
            'stack_errors': int(wrong[:, j].sum()), 'stack_fp': int(fp.sum()), 'stack_fn': int(fn.sum()),
            'stack_errors_correct_source_histogram_0_to_7': hist.tolist(),
            'stack_errors_all_sources_wrong': int(hist[0]),
            'stack_errors_at_least_one_source_correct': int(hist[1:].sum()),
            'fp_all_sources_wrong': int((fp & (correct[:, j] == 0)).sum()),
            'fn_all_sources_wrong': int((fn & (correct[:, j] == 0)).sum()),
            'all_sources_wrong_rows': int((correct[:, j] == 0).sum()),
            'stack_correct_despite_all_sources_wrong': int(((~wrong[:, j]) & (correct[:, j] == 0)).sum()),
        })
    repaired = np.where(wrong & (correct > 0), y, stack)
    return rows, correct, competition_score(y, repaired)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for path, expected in config['input_sha256'].items():
        assert sha256(path) == expected, path
    out = Path(config['output'])
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    root = Path(config['nested_report'])
    plan = json.loads((root/'splits.json').read_text())
    validate_plan(plan)
    ids = plan['item_ids']
    loc = {v: i for i, v in enumerate(ids)}
    frame = pd.read_csv(config['labels'], dtype={'item_id': str})
    assert frame.item_id.is_unique and set(frame.item_id) == set(ids)
    frame = frame.set_index('item_id')
    y0 = frame.loc[ids, TARGET_COLUMNS].to_numpy()
    assert np.isfinite(y0).all() and np.isin(y0, [0, 1]).all()
    y = y0.astype(np.int8)
    with np.load(root/'evaluation/predictions.npz', allow_pickle=False) as z:
        assert z['item_id'].astype(str).tolist() == ids
        assert np.array_equal(z['labels'], y)
        stack = z['stack7_binary'].copy()
        folds = z['outer_fold'].copy()
    baseline = competition_score(y, stack)
    expected = json.loads((root/'evaluation/results.json').read_text())['pooled']['stack7']['metrics']
    assert max(abs(baseline[k]-expected[k]) for k in baseline) < 1e-12
    raw = np.full((len(ids), 11, 7), np.nan)
    votes = {k: np.full((len(ids), 11, 7), -1, dtype=np.int8) for k in ('block_v2', 'direct')}
    reconciled_q = np.full((len(ids), 7), np.nan)
    recipes = []
    for split in plan['outer_splits']:
        outer = split['outer']; cal = split['cal_ids']; held = split['held_ids']
        ix = [loc[v] for v in held]
        assert np.all(folds[ix] == outer)
        yc = frame.loc[cal, TARGET_COLUMNS].to_numpy(np.int8)
        for s, source in enumerate(SOURCES):
            p = root/f'fits/o{outer}_dev_{source}'
            report = json.loads((p/'fit_report.json').read_text())
            assert report['status'] == 'completed' and report['source'] == source
            assert report.get('predict_ids_sha256', report.get('predict_id_sha256')) == ids_sha256(cal+held)
            fit_hash = report.get('train_ids_sha256', report.get('fit_id_sha256'))
            assert fit_hash == ids_sha256(split['dev_ids'])
            pred_hash = report.get('predictions_sha256', report.get('prediction_sha256'))
            assert pred_hash == sha256(p/'predictions.npz')
            assert report.get('columns', report.get('target_columns')) == TARGET_COLUMNS
            prob = load_predictions(p/'predictions.npz', cal+held)
            pc, ph = prob[:len(cal)], prob[len(cal):]
            recipe = fit_block_calibration_v2(yc, pc, pc[:, :10])
            thresholds = optimize_f1_thresholds(yc, pc)
            raw[ix, :, s] = ph
            votes['block_v2'][ix, :, s] = apply_block_calibration_v2(ph, ph[:, :10], recipe)
            votes['direct'][ix, :, s] = (ph >= thresholds).astype(np.int8)
            q = recipe['quality']
            reconciled_q[ix, s] = enforce_quality_consistency(ph, q['alpha'], q['rule'])[:, -1]
            recipes.append({'outer': outer, 'source': source, 'cal_ids_sha256': ids_sha256(cal),
                            'held_ids_sha256': ids_sha256(held), 'block_recipe': recipe,
                            'direct_thresholds': thresholds.tolist()})
    assert np.isfinite(raw).all() and np.isfinite(reconciled_q).all()
    assert np.array_equal(votes['block_v2'][:, :10], votes['direct'][:, :10])
    results = {'status': 'completed', 'rows': len(ids), 'sources': list(SOURCES), 'baseline': baseline,
               'variants': {}, 'source_metrics': [], 'per_outer': []}
    saved = {'item_id': np.asarray(ids), 'labels': y, 'outer_fold': folds, 'stack_binary': stack,
             'source_raw': raw, 'source_reconciled_quality': reconciled_q}
    for variant, v in votes.items():
        rows, correct, oracle = error_partition(y, stack, v)
        singles = []
        for j, name in enumerate(TARGET_COLUMNS[:10]):
            mask = (y[:, :10].sum(axis=1) == 1) & (y[:, j] == 1) & (stack[:, -1] == 1)
            singles.append({'true_defect': name, 'quality_fp': int(mask.sum()),
                            'all_quality_sources_wrong': int((mask & (correct[:, -1] == 0)).sum()),
                            'all_defect_sources_miss': int((mask & (correct[:, j] == 0)).sum()),
                            'all_sources_miss_both': int((mask & (correct[:, j] == 0) & (correct[:, -1] == 0)).sum())})
        results['variants'][variant] = {'per_label': rows, 'singleton_quality_fp': singles,
                                       'oracle_repair_metrics': oracle,
                                       'oracle_repair_delta': oracle['score']-baseline['score']}
        saved[variant+'_votes'] = v
        saved[variant+'_correct_sources'] = correct.astype(np.int8)
        for outer in range(3):
            m = folds == outer
            rows_o, _, _ = error_partition(y[m], stack[m], v[m])
            results['per_outer'].append({'variant': variant, 'outer': outer, 'per_label': rows_o})
        for s, source in enumerate(SOURCES):
            results['source_metrics'].append({'variant': variant, 'source': source,
                'metrics': competition_score(y, v[:, :, s]),
                'per_label': {name: {'f1': float(f1_score(y[:, j], v[:, j, s], zero_division=0)),
                    'raw_ap': float(average_precision_score(y[:, j], raw[:, j, s]))}
                    for j, name in enumerate(TARGET_COLUMNS)},
                'reconciled_quality_ap': float(average_precision_score(y[:, -1], reconciled_q[:, s]))})
    np.savez_compressed(out/'predictions.npz', **saved)
    (out/'recipes.json').write_text(json.dumps(recipes, indent=2)+'\n')
    results.update(seconds=time.monotonic()-started, config_sha256=sha256(args.config),
                   input_sha256=config['input_sha256'], predictions_sha256=sha256(out/'predictions.npz'),
                   recipes_sha256=sha256(out/'recipes.json'), limitations=config['limitations'])
    (out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps({'status': 'completed', 'rows': len(ids), 'seconds': results['seconds'],
                     'quality': results['variants']['block_v2']['per_label'][-1]}), flush=True)


if __name__ == '__main__':
    main()
