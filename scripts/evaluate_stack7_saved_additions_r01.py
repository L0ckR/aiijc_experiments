"""Predeclared saved-probability additions to actual Stack7, outer 0 only."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS
from src.metrics import competition_score

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path, value): Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def unique(ids):
    ids = list(map(str, ids))
    if not ids or len(set(ids)) != len(ids): raise ValueError('empty or duplicate IDs')
    return ids

def probability(x, n, width=11):
    x = np.asarray(x)
    if x.shape != (n, width) or x.dtype.kind != 'f' or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)): raise ValueError('invalid probabilities')
    return x.astype(np.float64, copy=False)

def binary(x, n):
    x = np.asarray(x)
    if x.shape != (n, 11) or not np.isin(x, [0, 1]).all(): raise ValueError('invalid binary matrix before cast')
    return x.astype(np.int8)

def labels(path, ids):
    wanted = set(ids)
    with Path(path).open(newline='') as f:
        rows = {r['item_id']: [int(r[c]) for c in TARGET_COLUMNS] for r in csv.DictReader(f) if r['item_id'] in wanted}
    if set(rows) != wanted: raise ValueError('label IDs missing')
    return binary([rows[i] for i in ids], len(ids))

def align(path, key, wanted, expected):
    with np.load(path, allow_pickle=False) as z:
        ids = unique(z['item_id']); x = probability(z[key], len(ids))
    if ids != expected: raise ValueError('source ordering differs from producer split: ' + path)
    index = {v: i for i, v in enumerate(ids)}
    return x[[index[i] for i in wanted]]

def stats(y, b):
    tp = ((y == 1) & (b == 1)).sum(0); fp = ((y == 0) & (b == 1)).sum(0); fn = ((y == 1) & (b == 0)).sum(0)
    m = competition_score(y, b)
    m.update(tp=tp.tolist(), fp=fp.tolist(), fn=fn.tolist(), quality_points=10*m['quality_f1'], defect_points=10*m['artefacts_f1'])
    return m

def bootstrap_all(y, bits, comparisons):
    """Shared paired resamples; every score uses its resampled defect supports."""
    names = list(bits); matrices = []
    for name in names:
        b = bits[name]
        matrices.append(np.stack([(y == 1) & (b == 1), (y == 0) & (b == 1), (y == 1) & (b == 0)], -1).reshape(len(y), 33))
    design = np.concatenate(matrices, 1).astype(np.float64)
    groups = [np.flatnonzero(y[:, -1] == q) for q in (0, 1)]
    rng = np.random.default_rng(20260910); draws = []
    with threadpool_limits(limits=4):
        for _ in range(20):
            weights = np.zeros((100, len(y)))
            for g in groups: weights[:, g] = rng.multinomial(len(g), np.full(len(g), 1/len(g)), size=100)
            counts = (weights @ design).reshape(100, len(names), 11, 3)
            tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
            den = 2*tp + fp + fn
            f1 = np.divide(2*tp, den, out=np.zeros_like(tp), where=den != 0)
            support = (tp + fn)[..., :10]
            defects = (f1[..., :10]*support).sum(-1) / support.sum(-1)
            quality = f1[..., -1]
            draws.append(np.stack([10*(quality+defects), 10*quality, 10*defects], -1))
    draws = np.concatenate(draws)
    for comp in comparisons:
        delta = draws[:, names.index(comp['name'])] - draws[:, names.index(comp['baseline'])]
        comp['conditional_ci95'] = dict(zip(['score', 'quality_points', 'defect_points'], np.quantile(delta, [.025, .975], axis=0).T.tolist()))
    return {'reps': 2000, 'seed': 20260910, 'strata': 'held quality class', 'shared_paired_draws': True}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', type=Path, required=True); args = ap.parse_args()
    c = read(args.config); start = time.monotonic()
    if c['alpha'] != .2 or c['seeds'] != [42, 43]: raise ValueError('fixed recipe changed')
    for path, expected in c['input_sha256'].items():
        if sha(path) != expected: raise ValueError('input pin changed: ' + path)
    out = Path(c['output'])
    if out.exists(): raise FileExistsError(out)
    split = read(c['splits']); outer = split['outer_splits'][0]
    dev, cal, held = [unique(outer[k]) for k in ('dev_ids', 'cal_ids', 'held_ids')]
    if [len(dev), len(cal), len(held)] != [3976, 1985, 3003] or set(dev)&(set(cal)|set(held)) or set(cal)&set(held): raise ValueError('Stack7 split')
    dc = unique(read(c['dino_manifest'])['parts']['calibration']['ids']); dh = held
    excluded = set(dc)|set(dh); dt = [i for i in split['item_ids'] if i not in excluded]
    with Path(c['dino_folds']).open(newline='') as f: fold0 = [r['item_id'] for r in csv.DictReader(f) if int(r['fold']) == 0]
    if set(fold0) != set(held) or [len(dt), len(dc)] != [5461, 500] or set(dc)&set(held): raise ValueError('DINO split')
    common = [i for i in cal if i in set(dc)]
    if len(common) != 157 or set(common) & (set(dt) | set(dev)): raise ValueError('unsafe common calibration')
    ci = np.asarray([cal.index(i) for i in common])
    with np.load(c['stack_predictions'], allow_pickle=False) as z:
        global_ids = unique(z['item_id']); idx = {v: i for i, v in enumerate(global_ids)}
        basebits = binary(z['stack7_binary'], len(global_ids))[[idx[i] for i in held]]
        sqc = probability(z['o0_stack7_cal_q'], len(cal)); sqh = probability(z['o0_stack7_held_q'], len(held))
        sdc = probability(z['o0_stack7_cal_d'], len(cal), 10); sdh = probability(z['o0_stack7_held_d'], len(held), 10)
    old = next(x for x in read(c['stack_results'])['per_outer'] if x['outer'] == 0 and x['method'] == 'stack7')
    if not np.array_equal(apply_block_calibration_v2(sqh, sdh, old['recipe']), basebits): raise ValueError('cached Stack7 baseline replay differs')
    branches, raw = [], {}
    for b in c['branches']:
        kd = b['kind'] == 'kd'; ids = cal if kd else common; expected = cal+held if kd else dc+held
        source = align(b['path'], b['raw_key'], ids+held, expected); key = b['name']
        if kd and 'unadapted' in key:
            with np.load(c['kd_parent_predictions'], allow_pickle=False) as z:
                if unique(z['o0_item_id']) != expected or not np.array_equal(source, z[f"o0_stack7_kd_seed{b['seed']}_raw"]): raise ValueError('KD original matched control changed')
        q = np.concatenate([sqc if kd else sqc[ci], sqh]); d = np.concatenate([sdc if kd else sdc[ci], sdh])
        raw[key+'_q'] = .8*q+.2*source; raw[key+'_d'] = .8*d+.2*source[:, :10]
        branches.append((b, ids))
    if len(branches) != 10 or len({b['name'] for b, _ in branches}) != 10: raise ValueError('expected fixed ten source arms')
    out.mkdir(parents=True)
    raw.update(cal_item_id=np.array(cal), common_cal_item_id=np.array(common), held_item_id=np.array(held))
    raw_path = out/'raw_mixes_before_calibration.npz'; np.savez_compressed(raw_path, **raw); raw_hash = sha(raw_path)
    write(out/'raw_complete_before_calibration.json', {'raw_sha256': raw_hash, 'config_sha256': sha(args.config), 'common_cal': len(common), 'source_arms': len(branches)})
    # All mixtures are frozen. The following stage uses calibration labels only.
    yc = labels(c['labels'], cal); baseline_recipe = fit_block_calibration_v2(yc, sqc, sdc)
    if baseline_recipe != old['recipe']: raise ValueError('matched Stack7 full-calibration replay failed')
    frozen, recipes = {'stack7_original': basebits}, {}
    thresholds = optimize_f1_thresholds(yc[ci, :10], sdc[ci])
    frozen['stack7_cal157'] = np.column_stack([sdh >= thresholds, basebits[:, -1]]).astype(np.int8)
    recipes['stack7_cal157'] = {'defect_thresholds': thresholds.tolist(), 'quality': 'exact original Stack7 final bit', 'cal_ids': common}
    for b, ids in branches:
        key, n = b['name'], len(ids); q, d = raw[key+'_q'], raw[key+'_d']
        if b['kind'] == 'kd':
            recipe = fit_block_calibration_v2(yc, q[:n], d[:n]); bits = apply_block_calibration_v2(q[n:], d[n:], recipe)
            frozen[key+'_full11'] = bits.copy(); recipes[key] = {'recipe': recipe, 'cal_ids': ids}
        else:
            thresholds = optimize_f1_thresholds(yc[ci, :10], d[:n]); bits = np.column_stack([d[n:] >= thresholds, basebits[:, -1]]).astype(np.int8)
            recipes[key] = {'defect_thresholds': thresholds.tolist(), 'quality': 'exact original Stack7 final bit', 'cal_ids': ids}
        bits[:, -1] = basebits[:, -1]; frozen[key+'_defects_only'] = bits
    for key, bits in frozen.items():
        binary(bits, len(held))
        if key.endswith('defects_only') and not np.array_equal(bits[:, -1], basebits[:, -1]): raise ValueError('quality bit changed')
    bin_path, rec_path = out/'binaries_before_held.npz', out/'recipes.json'
    np.savez_compressed(bin_path, held_item_id=np.array(held), **frozen); write(rec_path, recipes)
    gates = {'raw_sha256': raw_hash, 'binaries_sha256': sha(bin_path), 'recipes_sha256': sha(rec_path)}
    write(out/'recipes_complete_before_held.json', gates)
    # Only now obtain held labels for scoring; no recipe/weight/seed selection.
    y = labels(c['labels'], held); results = {key: stats(y, bits) for key, bits in frozen.items()}
    if results['stack7_original']['score'] != old['metrics']['score']: raise ValueError('baseline metric replay failed')
    comparisons = []
    def compare(name, baseline):
        comparisons.append({'name': name, 'baseline': baseline, **{k+'_delta': results[name][k]-results[baseline][k] for k in ('score', 'quality_points', 'defect_points')}})
    for key in frozen:
        if key != 'stack7_original': compare(key, 'stack7_original')
        if key.startswith('dino_'): compare(key, 'stack7_cal157')
    for seed in (42, 43):
        for suffix in ('full11', 'defects_only'): compare(f'kd_adapted_seed{seed}_{suffix}', f'kd_unadapted_seed{seed}_{suffix}')
        for arm in ('depth12_3ep', 'depth4_6ep'): compare(f'dino_{arm}_seed{seed}_defects_only', f'dino_depth4_3ep_seed{seed}_defects_only')
    boot = bootstrap_all(y, frozen, comparisons)
    write(out/'results.json', {'status': 'completed', 'results': results, 'comparisons': comparisons, 'bootstrap': boot, 'config_sha256': sha(args.config), 'runner_sha256': sha(__file__), 'gates': gates, 'seconds': time.monotonic()-start, 'limitations': ['One reused outer-held3003, not pooled nested8964 or LB.', 'Fixed 0.2, no seed averaging or selected defect subset.', 'DINO cal157 is diagnostically safe but too small for automatic promotion.', 'Parent source training/checkpoint replay evidence is inherited; no new source training.']})
    print(json.dumps({'status': 'completed', 'scores': {k: v['score'] for k, v in results.items()}, 'seconds': time.monotonic()-start}), flush=True)

if __name__ == '__main__': main()
