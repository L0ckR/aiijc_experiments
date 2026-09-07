"""Evaluate fixed logical postprocessing without fitting to test predictions."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.evaluate_image_candidate import calibration_splits, load_predictions
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds


def postprocess(prediction, policy):
    result = prediction.copy()
    if policy == 'good_clears_defects':
        result[result[:, -1].astype(bool), :-1] = 0
    elif policy == 'quality_from_defects':
        result[:, -1] = ~result[:, :-1].any(axis=1)
    elif policy != 'unchanged':
        raise ValueError('Unknown consistency policy')
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    labels = pd.read_csv(root / 'data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    config = json.loads((root / 'models/ensemble_runB_per_class.json').read_text())
    weights = np.asarray(config['weights'])
    raw = sum(load_predictions(root / path, labels.index) * weights[:, i] for i, path in enumerate(config['sources']))
    p = enforce_quality_consistency(raw, config['quality_alpha'], config['quality_rule'])
    y = labels[TARGET_COLUMNS].to_numpy()
    folds = pd.read_csv(root / 'models/folds.csv', dtype={'item_id': str}).set_index('item_id').loc[labels.index, 'fold'].to_numpy()
    prediction = np.zeros_like(y)
    for fit, valid in calibration_splits(y, folds):
        prediction[valid] = p[valid] >= optimize_thresholds(y[fit], p[fit])
    results = []
    for policy in ['unchanged', 'good_clears_defects', 'quality_from_defects']:
        candidate = postprocess(prediction, policy)
        result = {'policy': policy, 'metrics': competition_score(y, candidate),
                  'changed_labels': int((candidate != prediction).sum()),
                  'good_with_defects': int((candidate[:, -1].astype(bool) & candidate[:, :-1].any(axis=1)).sum()),
                  'low_without_defects': int((~candidate[:, -1].astype(bool) & ~candidate[:, :-1].any(axis=1)).sum()),
                  'fold_metrics': [competition_score(y[folds == fold], candidate[folds == fold]) for fold in range(3)]}
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {'results': results, 'note': 'Threshold fitting held out across original folds, but original '
              'model and weight selection used OOF labels. Fixed postprocessing diagnostics only; '
              'no test data used, no final submission changed.'}
    (root / 'reports/label_consistency.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
