"""Measure quality error budgets and audit the effective near-good weighting.

All error repairs are oracle counterfactuals, never candidate predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_single_models import evaluate
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config['output'])
    if (output / 'results.json').exists():
        raise FileExistsError('Use a fresh audit result')
    labels = pd.read_csv(config['labels'], dtype={'item_id': str}).set_index('item_id')
    folds = pd.read_csv(config['folds'], dtype={'item_id': str}).set_index('item_id')
    baseline = pd.read_csv(config['baseline'], dtype={'item_id': str}).set_index('item_id')
    expected = folds.index[folds.fold == 0]
    assert baseline.index.is_unique and set(baseline.index) == set(expected)
    y = labels.loc[baseline.index, TARGET_COLUMNS].to_numpy()
    p = baseline[['p_' + c for c in TARGET_COLUMNS]].to_numpy()
    metrics, binary = evaluate(y, p, calibration_splits(y))
    base_score = metrics['cross_calibrated']['score']
    truth, prediction = y[:, -1].astype(bool), binary[:, -1]
    false_positive = ~truth & prediction
    false_negative = truth & ~prediction
    confusion = {
        'tp': int((truth & prediction).sum()),
        'fp': int(false_positive.sum()),
        'fn': int(false_negative.sum()),
        'tn': int((~truth & ~prediction).sum()),
    }
    corrections = []
    for count in [20, 40, 60, 80]:
        for mode, eligible, value in [('remove_fp', false_positive, False), ('recover_fn', false_negative, True)]:
            selected = np.flatnonzero(eligible)[:count]
            assert len(selected) == count
            repaired = binary.copy()
            repaired[selected, -1] = value
            score = competition_score(y, repaired)
            assert score['artefacts_f1'] == metrics['cross_calibrated']['artefacts_f1']
            corrections.append({'kind': mode, 'corrected_objects': count, 'oracle_score_delta': score['score'] - base_score})
    defect_budgets = []
    for names in [['simple'], ['lowpoly'], ['noisy'], ['simple', 'lowpoly', 'noisy'], ['open', 'artifacts'], ['intersection', 'scale']]:
        columns = [TARGET_COLUMNS.index('OUTPUT:' + name) for name in names]
        eligible = false_positive & y[:, columns].any(1)
        repaired = binary.copy()
        repaired[eligible, -1] = False
        defect_budgets.append({'defects': names, 'quality_false_positives_with_any': int(eligible.sum()), 'oracle_quality_only_score_delta': competition_score(y, repaired)['score'] - base_score})
    train = labels.loc[folds.index[folds.fold != 2], TARGET_COLUMNS].to_numpy()
    selected = train[:, :-1].sum(1) <= 1
    normalizer = np.where(selected, 2., 1.).mean()
    sources = [config['baseline'], config['labels'], config['folds'], str(args.config), __file__]
    hashes = {}
    for source in sources:
        with open(source, 'rb') as stream:
            hashes[source] = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = {
        'rows': len(y), 'baseline': metrics['cross_calibrated'],
        'quality_confusion': confusion, 'oracle_repairs': corrections,
        'oracle_defect_budgets': defect_budgets,
        'near_good_weight_audit': {'train_rows': len(train), 'selected_rows': int(selected.sum()), 'selected_fraction': float(selected.mean()), 'effective_selected_weight': float(2 / normalizer), 'effective_other_weight': float(1 / normalizer)},
        'source_sha256': hashes,
        'finished_at': datetime.now(timezone.utc).isoformat(),
        'limitations': 'Reused original-fold0 OOF development predictions with three-way cross-calibration. Oracle repairs assume no new errors and do not measure an achievable or validated gain; overlapping defect budgets are not additive. No training or test/LB fitting.',
    }
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    main()
