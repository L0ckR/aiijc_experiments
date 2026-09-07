"""Compare threshold regularization using labels only from calibration folds."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.evaluate_image_candidate import calibration_splits, load_predictions
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def grid_thresholds(y, probability, step=.01, radius=0):
    grid = np.arange(step, 1, step)
    thresholds = []
    for j in range(y.shape[1]):
        if not y[:, j].any():
            thresholds.append(1.)
            continue
        predictions = probability[:, j, None] >= grid
        tp = (predictions & y[:, j, None].astype(bool)).sum(axis=0)
        score = 2 * tp / np.maximum(predictions.sum(axis=0) + y[:, j].sum(), 1)
        if radius:
            score = np.array([score[max(0, i-radius):min(len(score), i+radius+1)].mean()
                              for i in range(len(score))])
        best = np.flatnonzero(score == score.max())
        thresholds.append(grid[best[len(best)//2]])
    return np.asarray(thresholds)


def main():
    root = Path(__file__).resolve().parents[1]
    labels = pd.read_csv(root / 'data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    config = json.loads((root / 'models/ensemble_runB_per_class.json').read_text())
    weights = np.asarray(config['weights'])
    raw = sum(load_predictions(root / path, labels.index) * weights[:, i] for i, path in enumerate(config['sources']))
    p = enforce_quality_consistency(raw, config['quality_alpha'], config['quality_rule'])
    y = labels[TARGET_COLUMNS].to_numpy()
    folds = pd.read_csv(root / 'models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[labels.index, 'fold'].to_numpy()
    methods = [('exact', optimize_thresholds),
               ('grid_01', lambda y, p: grid_thresholds(y, p, .01)),
               ('grid_02', lambda y, p: grid_thresholds(y, p, .02)),
               ('grid_05', lambda y, p: grid_thresholds(y, p, .05)),
               ('smooth_02', lambda y, p: grid_thresholds(y, p, .01, 2)),
               ('smooth_05', lambda y, p: grid_thresholds(y, p, .01, 5))]
    results = []
    for name, calibrate in methods:
        predicted = np.zeros_like(y)
        fold_metrics, fold_thresholds = [], []
        for fit, valid in calibration_splits(y, folds):
            t = calibrate(y[fit], p[fit])
            predicted[valid] = p[valid] >= t
            fold_metrics.append(competition_score(y[valid], predicted[valid]))
            fold_thresholds.append(t.tolist())
        t = calibrate(y, p)
        result = {'method': name, 'heldout_threshold_metrics': competition_score(y, predicted),
                  'fold_metrics': fold_metrics, 'fold_thresholds': fold_thresholds,
                  'all_oof_tuned_metrics': competition_score(y, p >= t),
                  'all_oof_thresholds': dict(zip(TARGET_COLUMNS, t.tolist()))}
        results.append(result)
        print(name, result['heldout_threshold_metrics'], flush=True)
    report = {'note': 'OOF diagnostic only: existing weights and quality rule were selected using OOF. '
                      'Only threshold fitting is held out. No test data used, no submission changed.',
              'results': results}
    (root / 'reports/threshold_stability.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
