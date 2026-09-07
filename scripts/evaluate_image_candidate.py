"""Compare a backbone on one fold or complete aligned out-of-fold predictions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def load_predictions(path, ids):
    frame = pd.read_csv(path, dtype={'item_id': str}).set_index('item_id')
    if not frame.index.is_unique or not set(ids).issubset(frame.index):
        raise ValueError(f'Duplicate or missing IDs: {path}')
    values = frame.loc[ids, [f'p_{c}' for c in TARGET_COLUMNS]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f'Invalid probabilities: {path}')
    return values


def calibration_splits(y, fold_ids=None):
    if fold_ids is None:
        return list(MultilabelStratifiedKFold(3, shuffle=True, random_state=2026).split(y, y))
    unique = np.unique(fold_ids)
    if len(fold_ids) != len(y) or len(unique) != 3 or not np.array_equal(unique, [0, 1, 2]):
        raise ValueError('Full OOF comparison requires folds 0, 1 and 2')
    return [(np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)) for fold in unique]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', required=True)
    parser.add_argument('--fold', type=int, default=0, help='-1 compares all three completed folds')
    args = parser.parse_args()
    directory = Path(args.models)
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv('models/folds.csv', dtype={'item_id': str}).set_index('item_id')
    candidate_folds = pd.read_csv(directory / 'folds.csv', dtype={'item_id': str}).set_index('item_id')
    if not folds.index.is_unique or not candidate_folds.index.is_unique:
        raise ValueError('Duplicate fold IDs')
    if not np.array_equal(folds.loc[labels.index, 'fold'], candidate_folds.loc[labels.index, 'fold']):
        raise ValueError('Different fold assignments')
    full_oof = args.fold == -1
    ids = labels.index if full_oof else labels.index[folds.loc[labels.index, 'fold'].to_numpy() == args.fold]
    if not len(ids):
        raise ValueError('Empty validation fold')
    candidate_path = directory / ('oof_image.csv' if full_oof else f'oof_image_fold_{args.fold}.csv')
    candidate_ids = pd.read_csv(candidate_path, dtype={'item_id': str}).item_id
    if set(candidate_ids) != set(ids):
        raise ValueError('Candidate must contain exactly the requested validation IDs')
    candidate = load_predictions(candidate_path, ids)
    config = json.loads(Path('models/ensemble_runB_per_class.json').read_text())
    weights = np.asarray(config['weights'])
    base = sum(load_predictions(path, ids) * weights[:, i] for i, path in enumerate(config['sources']))
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy()
    splits = calibration_splits(y, folds.loc[ids, 'fold'].to_numpy() if full_oof else None)
    results = []
    for share in [0, .1, .25, .5, .75, 1]:
        probability = enforce_quality_consistency(
            base * (1 - share) + candidate * share,
            config['quality_alpha'], config['quality_rule'])
        prediction = np.zeros_like(y)
        for fit, valid in splits:
            threshold = optimize_thresholds(y[fit], probability[fit])
            prediction[valid] = probability[valid] >= threshold
        result = {'candidate_share': share,
                  'cross_calibrated_metrics': competition_score(y, prediction),
                  'same_rows_tuned_metrics': competition_score(y, probability >= optimize_thresholds(y, probability)),
                  'split_metrics': [competition_score(y[valid], prediction[valid]) for _, valid in splits]}
        results.append(result)
        print(json.dumps(result), flush=True)
    baseline = results[0]['cross_calibrated_metrics']['score']
    for result in results:
        result['delta_from_baseline'] = result['cross_calibrated_metrics']['score'] - baseline
        result['split_deltas'] = [current['score'] - original['score']
                                  for current, original in zip(result['split_metrics'], results[0]['split_metrics'])]
    report = {'candidate': str(directory), 'fold': args.fold, 'rows': len(ids), 'results': results,
              'primary_comparison_share': .25,
              'note': ('Full OOF: thresholds fitted on two original folds and evaluated on the third. '
                       if full_oof else 'Single-fold gate only. Thresholds cross-calibrated within this fold. ') +
                      'For the EfficientNet experiment, .25 is the primary share after its fold-0 gate; '
                      'checkpoint selection and original ensemble weights already used its labels. '
                      'Not independent model validation or a leaderboard estimate. '
                      'Quality rule and alpha fixed to the original ensemble; no model promoted.'}
    name = 'full_oof_ensemble_comparison.json' if full_oof else f'fold_{args.fold}_ensemble_comparison.json'
    (directory / name).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
