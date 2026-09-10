"""Fixed saved quality-only endpoints versus nested stack7 on common held IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import TARGET_COLUMNS


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(y, b):
    assert y.shape == b.shape and y.shape[1] == 11
    q = float(f1_score(y[:, -1], b[:, -1], zero_division=0))
    d = float(f1_score(y[:, :10], b[:, :10], average='weighted', zero_division=0))
    return dict(quality_f1=q, defects_f1=d, score=10 * (q + d))


def confusion(y, b):
    return {name: int(((y == truth) & (b == pred)).sum())
            for name, truth, pred in [('tp', 1, 1), ('fp', 0, 1), ('fn', 1, 0), ('tn', 0, 0)]}


def binary_f1(y, b):
    tp = np.count_nonzero(y & b)
    denominator = np.count_nonzero(y) + np.count_nonzero(b)
    return 2 * tp / denominator if denominator else 0.0


def bootstrap(y, base, candidate, repetitions=2000, seed=20260910):
    rng = np.random.default_rng(seed)
    y, base, candidate = (x.astype(bool) for x in (y, base, candidate))
    delta = np.empty(repetitions)
    for i in range(repetitions):
        take = rng.integers(0, len(y), len(y))
        delta[i] = 10 * (binary_f1(y[take], candidate[take]) - binary_f1(y[take], base[take]))
    return dict(replicates=repetitions, seed=seed, ci95=np.quantile(delta, [.025, .975]).tolist(),
                conditional_on_fixed_predictions=True)


def main(config_path):
    config = json.loads(config_path.read_text())
    for file, expected in config['input_sha256'].items():
        assert sha(file) == expected, file
    out = Path(config['output'])
    assert not out.exists()
    parts = json.loads(Path(config['manifest']).read_text())['parts']
    known = sum((parts[p]['ids'] for p in ['train', 'calibration', 'screen']), [])
    with np.load(config['experts'], allow_pickle=False) as z:
        experts = {k: z[k].copy() for k in z.files}
    with np.load(config['stack'], allow_pickle=False) as z:
        stack = {k: z[k].copy() for k in ['item_id', 'labels', 'outer_fold', 'stack_binary']}
    ids = experts['item_id'].astype(str)
    sid = stack['item_id'].astype(str)
    assert len(ids) == len(set(ids)) == 5890 and len(sid) == len(set(sid)) == 8964
    assert len(known) == len(set(known)) == 3074
    assert set(ids) == set(sid) - set(known)
    index = pd.Index(sid).get_indexer(ids)
    assert (index >= 0).all()
    base, fold = stack['stack_binary'][index], stack['outer_fold'][index]
    assert base.shape == (5890, 11) and np.isin(base, [0, 1]).all()
    frozen = {'item_id': ids, 'outer_fold': fold, 'stack_binary': base}
    for seed in [42, 43]:
        for arm in ['uniform', 'good_x2', 'rare_good']:
            b = experts[f'{arm}_seed{seed}_b']
            assert b.shape == (5890,) and np.isin(b, [0, 1]).all()
            splice = base.copy()
            splice[:, -1] = b
            assert np.array_equal(splice[:, :10], base[:, :10])
            frozen[f'{arm}_seed{seed}'] = splice
    out.mkdir(parents=True)
    np.savez_compressed(out / 'fixed_splices.npz', **frozen)
    canonical = pd.read_csv(config['labels']).set_index('item_id')
    yall = canonical.loc[sid, TARGET_COLUMNS].to_numpy('i1')
    assert np.array_equal(yall, stack['labels'])
    assert np.isin(yall, [0, 1]).all()
    all_score = metrics(yall, stack['stack_binary'])
    assert abs(all_score['score'] - config['expected_full_stack_score']) < 1e-12
    y = yall[index]
    baseline = metrics(y, base)
    records = []
    for seed in [42, 43]:
        for arm in ['uniform', 'good_x2', 'rare_good']:
            splice = frozen[f'{arm}_seed{seed}']
            measure = metrics(y, splice)
            per_fold = {}
            for f in [0, 1, 2]:
                take = fold == f
                if take.any():
                    fm, bm = metrics(y[take], splice[take]), metrics(y[take], base[take])
                    per_fold[str(f)] = dict(rows=int(take.sum()), candidate=fm, baseline=bm,
                                           delta_score=fm['score'] - bm['score'])
            records.append(dict(seed=seed, arm=arm, metrics=measure,
                                delta_score=measure['score'] - baseline['score'],
                                quality=confusion(y[:, -1], splice[:, -1]),
                                bootstrap=bootstrap(y[:, -1], base[:, -1], splice[:, -1]),
                                ten_stack_defects_exact=True, per_outer_fold=per_fold))
    result = dict(status='completed', full_stack_replay=all_score, rows=5890,
                  baseline=baseline, baseline_quality=confusion(y[:, -1], base[:, -1]),
                  records=records, config_sha256=sha(config_path),
                  fixed_splices_sha256=sha(out / 'fixed_splices.npz'),
                  limitations=config['limitations'])
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'baseline': baseline, 'records': [{k: r[k] for k in ['seed', 'arm', 'delta_score']} for r in records]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    main(parser.parse_args().config)
