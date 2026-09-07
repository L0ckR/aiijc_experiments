"""Reproducible descriptive label, raw-feature shift and aligned error audit."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble, cleaned_geometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_structure(y):
    defects = y[:, :10].astype(np.int64)
    cardinality = defects.sum(1)
    assert np.array_equal(y[:, -1], cardinality == 0)
    support = defects.sum(0)
    co = defects.T @ defects
    lift = co * len(y) / np.outer(support, support)
    pairs = [{'a': TARGET_COLUMNS[i], 'b': TARGET_COLUMNS[j], 'count': int(co[i, j]),
              'lift': float(lift[i, j]), 'p_b_given_a': float(co[i, j] / support[i])}
             for i in range(10) for j in range(i + 1, 10)]
    return cardinality, {'rows': len(y), 'supports': dict(zip(TARGET_COLUMNS, y.sum(0).astype(int).tolist())),
        'cardinality': {str(k): int((cardinality == k).sum()) for k in np.unique(cardinality)},
        'quality_no_defects_contradictions': 0, 'pairs': sorted(pairs, key=lambda p: p['lift'], reverse=True)}


def quality_groups(y, pred, cardinality):
    assert np.isin(pred, [0, 1]).all()
    truth = y[:, -1].astype(bool)
    prediction = pred[:, -1].astype(bool)
    def group(mask):
        pos = int(truth[mask].sum())
        neg = int(mask.sum()) - pos
        tp = int((mask & truth & prediction).sum())
        fp = int((mask & ~truth & prediction).sum())
        fn = int((mask & truth & ~prediction).sum())
        return {'rows': int(mask.sum()), 'positives': pos, 'tp': tp, 'fp': fp, 'fn': fn,
                'recall': tp / pos if pos else None, 'false_positive_rate': fp / neg if neg else None}
    return {'all': group(np.ones(len(y), dtype=bool)),
            'cardinality': {str(k): group(cardinality == k) for k in np.unique(cardinality)},
            'single_defect': {TARGET_COLUMNS[j]: group((cardinality == 1) & (y[:, j] == 1)) for j in range(10)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if (out / 'results.json').exists():
        raise FileExistsError('Preserve existing measurements')
    data = Path('data/AIC_data')
    train, _, _ = assemble(data, 'train')
    test, _, _ = assemble(data, 'test')
    train, test = cleaned_geometry(train), cleaned_geometry(test)
    labels = pd.read_csv(data / 'train.csv', dtype={'item_id': str}).set_index('item_id')
    assert labels.index.is_unique and set(labels.index) == set(train.index)
    assert train.index.is_unique and test.index.is_unique and not set(train.index) & set(test.index)
    columns = [c for c in train if c in test and pd.api.types.is_numeric_dtype(train[c])]
    train = train[columns].replace([np.inf, -np.inf], np.nan)
    test = test[columns].replace([np.inf, -np.inf], np.nan)
    frame = pd.concat([train, test])
    domain = np.r_[np.zeros(len(train)), np.ones(len(test))].astype(int)
    domain_prediction = np.full(len(frame), np.nan)
    domain_fold = np.full(len(frame), -1, dtype=int)
    fold_scores = []
    with threadpool_limits(limits=2):
        for fold, (fit, held) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(frame, domain)):
            model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=5, random_state=42))
            model.fit(frame.iloc[fit], domain[fit])
            domain_prediction[held] = model.predict_proba(frame.iloc[held])[:, 1]
            domain_fold[held] = fold
            fold_scores.append(float(roc_auc_score(domain[held], domain_prediction[held])))
    assert np.isfinite(domain_prediction).all() and (domain_fold >= 0).all()
    rng = np.random.default_rng(20260907)
    boot = []
    a, b = np.flatnonzero(domain == 0), np.flatnonzero(domain == 1)
    for _ in range(300):
        ix = np.r_[rng.choice(a, len(a)), rng.choice(b, len(b))]
        boot.append(roc_auc_score(domain[ix], domain_prediction[ix]))
    np.savez_compressed(out / 'domain_oof.npz', item_id=frame.index.to_numpy(str), y=domain,
                        probability=domain_prediction, fold=domain_fold)
    shifts = []
    for c in columns:
        tr, te = train[c].dropna(), test[c].dropna()
        row = {'feature': c, 'train_missing': float(train[c].isna().mean()), 'test_missing': float(test[c].isna().mean())}
        if len(tr) and len(te):
            tq, eq = tr.quantile([.1, .25, .5, .75, .9]), te.quantile([.1, .25, .5, .75, .9])
            iqr = tq.loc[.75] - tq.loc[.25]
            row.update(train_quantiles=tq.tolist(), test_quantiles=eq.tolist(),
                median_delta_over_train_iqr=float((eq.loc[.5] - tq.loc[.5]) / iqr) if iqr > 0 else None,
                ks=float(ks_2samp(tr, te).statistic))
        shifts.append(row)
    y = labels[TARGET_COLUMNS].to_numpy(np.int64)
    _, structure = label_structure(y)
    source = Path('experiments/ensembles/reports/20260907_current_full_stacking_fold0_r01/predictions.npz')
    saved = np.load(source, allow_pickle=False)
    ids = saved['item_id'].astype(str)
    assert len(ids) == len(set(ids))
    aligned = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int64)
    assert np.array_equal(aligned, saved['y'])
    card, substructure = label_structure(aligned)
    groups = {str(seed): quality_groups(aligned, saved[f'baseline_s{seed}'], card) for seed in (42, 43)}
    inputs = [str(data / 'train.csv'), str(source)] + [str(data / f'{split}_{name}.csv') for split in ['train', 'test'] for name in ['features', 'topology', 'stat_v1']]
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'rows_train': len(train), 'rows_test': len(test),
        'raw_feature_count': len(columns), 'domain_oof_auc': float(roc_auc_score(domain, domain_prediction)),
        'domain_fold_aucs': fold_scores, 'domain_conditional_bootstrap95': np.quantile(boot, [.025, .975]).tolist(),
        'raw_feature_shifts': sorted(shifts, key=lambda s: s.get('ks', -1), reverse=True),
        'label_structure': structure, 'fold0_label_structure': substructure, 'quality_error_groups': groups,
        'source_sha256': {p: sha(p) for p in inputs}, 'script_sha256': sha(__file__),
        'caveats': ['Domain classifier tests measured geometry/stat features, not all visual or semantic shifts.',
          'Bootstrap is conditional on saved OOF predictions; feature KS values are exploratory across808 tests.',
          'Quality error groups use true labels for diagnosis only, never as deployable features.',
          'Current predictors and calibrators were selected using development data; no independent validation gain measured.']}
    (out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'domain_auc': result['domain_oof_auc'], 'domain_ci': result['domain_conditional_bootstrap95'],
                      'cardinality': structure['cardinality'], 'quality_groups': groups}, indent=2), flush=True)


if __name__ == '__main__':
    main()
