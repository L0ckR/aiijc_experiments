"""Evaluate fixed cached recipes and export two genuine full-refit submissions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.cached_blend_selection_fold0 import crossfit
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.metrics import competition_score, optimize_quality_blend, enforce_quality_consistency
from src.paths import build_file_index


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path, ids):
    df = pd.read_csv(path, dtype={'item_id': str}).set_index('item_id')
    assert df.index.is_unique and set(ids).issubset(df.index)
    a = df.loc[ids, ['p_' + c for c in TARGET_COLUMNS]].to_numpy(float)
    assert a.shape == (len(ids), 11) and np.isfinite(a).all()
    assert ((a >= 0) & (a <= 1)).all()
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text()); out = Path(cfg['output'])
    assert not (out / 'results.json').exists()
    for name in ['stat05', 'stat10']:
        assert not (out / f'submission_{name}.csv').exists()
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv(cfg['folds'], dtype={'item_id': str}).set_index('item_id')
    assert labels.index.is_unique and folds.index.is_unique and set(labels.index) == set(folds.index)
    ids = labels.index[folds.loc[labels.index, 'fold'] == 0]
    assert len(ids) == 3003
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    test_ids = pd.Index(sorted(build_file_index('data/AIC_data/test', '.png')))
    assert len(test_ids) == 669
    valid = [load(p, ids) for p in cfg['validation_sources']]
    test = [load(p, test_ids) for p in cfg['test_sources']]
    for p in cfg['test_sources']:
        df = pd.read_csv(p, dtype={'item_id': str})
        assert len(df) == 669 and set(df.item_id) == set(test_ids)
    for p in cfg['full_refit_manifests']:
        m = json.loads(Path(p).read_text())
        assert m['full_refit'] is True and m.get('training_rows', m.get('rows')) == 8964
    old = json.loads(Path('output/spreadsheet/full_refit/blend.manifest.json').read_text())
    for p, sha in old['sources'].items():
        assert digest(p) == sha
    old_recipe = old['recipe']
    base_test = .5 * test[0] + .5 * test[1]
    old_binary = enforce_quality_consistency(base_test, old_recipe['alpha'], old_recipe['rule']) >= old_recipe['thresholds']
    old_csv = pd.read_csv('output/spreadsheet/full_refit/submission_blend.csv', dtype={'item_id': str}).set_index('item_id')
    assert np.array_equal(old_binary, old_csv.loc[test_ids, SUBMISSION_COLUMNS].to_numpy())
    splits = calibration_splits(y); outcomes = []; saved = {'item_id': ids.to_numpy(dtype=str)}
    all_sources = cfg['validation_sources'] + cfg['test_sources'] + cfg['full_refit_manifests'] + [cfg['folds'], 'data/AIC_data/train.csv']
    hashes = {p: digest(p) for p in all_sources}
    for name, stat_weight in [('baseline', 0.), ('stat05', .05), ('stat10', .1)]:
        w = [(1-stat_weight)/2, (1-stat_weight)/2, stat_weight]
        p = sum(a*b for a,b in zip(w, valid))
        pred, split_records = crossfit(y, p, splits)
        saved[name] = pred
        metrics = competition_score(y, pred)
        a, rule, thresholds, tuned = optimize_quality_blend(y, p)
        recipe = {'weights': w, 'alpha': a, 'rule': rule, 'thresholds': thresholds.tolist()}
        record = {'name': name, 'crossfit_metrics': metrics, 'split_records': split_records,
                  'same_fold_tuned': tuned, 'recipe': recipe}
        if name != 'baseline':
            raw_test = sum(a*b for a,b in zip(w, test))
            binary = (enforce_quality_consistency(raw_test, recipe['alpha'], rule) >= thresholds).astype(np.int8)
            frame = pd.DataFrame(binary, columns=SUBMISSION_COLUMNS)
            frame.insert(0, 'item_id', test_ids)
            assert frame.columns.tolist() == ['item_id', *SUBMISSION_COLUMNS]
            assert frame.item_id.is_unique and not frame.isna().any().any()
            path = out / f'submission_{name}.csv'; frame.to_csv(path, index=False)
            pd.DataFrame(raw_test, index=test_ids, columns=['p_'+c for c in TARGET_COLUMNS]).rename_axis('item_id').to_csv(out / f'probabilities_{name}.csv')
            record['submission'] = str(path)
            record['changed_cells_vs_lb_baseline'] = int(np.count_nonzero(binary != old_binary))
            record['changed_objects_vs_lb_baseline'] = int(np.any(binary != old_binary, axis=1).sum())
            manifest = {'recipe': recipe, 'components': cfg['components'], 'source_sha256': hashes,
                        'submission_sha256': digest(path), 'rows': 669, 'all_components_full_refit': True,
                        'calibration_rows': 3003, 'calibration_fold': 0, 'local_crossfit': metrics,
                        'leaderboard_score': None, 'note': 'Reused development fold; local score is not a measured test/LB score.'}
            (out / f'{name}.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        outcomes.append(record)
    np.savez_compressed(out / 'crossfit_predictions.npz', **saved)
    for x in outcomes:
        x['delta_from_baseline'] = x['crossfit_metrics']['score'] - outcomes[0]['crossfit_metrics']['score']
    (out / 'results.json').write_text(json.dumps({'outcomes': outcomes, 'source_sha256': hashes,
        'script_sha256': digest(__file__), 'config_sha256': digest(args.config),
        'baseline_test_recipe_reproduced': True, 'note': 'Fixed weights; fit-only crossfit calibration; final export calibration uses all fold0 labels. No test labels.'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
