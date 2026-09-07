"""Replay historical fold2 near-good evidence, then isolate quality calibration."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from scripts.neargood_blend_comparison import load
from scripts.production_text_softblend import bootstrap
from src.block_calibration import apply_block_calibration, fit_block_calibration
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend


def sha(p):
    with Path(p).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    c = json.loads(Path(args.config).read_text())
    out = Path(c['output'])
    if (out/'results.json').exists():
        raise FileExistsError('Fresh run required')
    source = json.loads(Path(c['historical_config']).read_text())
    ids = pd.read_csv(source['near_siglip'], dtype={'item_id': str}).item_id
    folds = pd.read_csv(source['folds'], dtype={'item_id': str}).set_index('item_id')
    if len(ids) != 2996 or not ids.is_unique or not (folds.loc[ids, 'fold'] == 2).all():
        raise ValueError('Exact fold2 contract')
    y = pd.read_csv(source['labels'], dtype={'item_id': str}).set_index('item_id').loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    sig = {key: load(source[key], ids) for key in ('old_siglip', 'near_siglip')}
    dino, stat = load(source['dino'], ids), load(source['stat'], ids)
    historical = np.load(c['historical_predictions'], allow_pickle=False)
    if not np.array_equal(historical['item_id'].astype(str), ids.to_numpy(str)):
        raise ValueError('Historical inline ID order mismatch')
    binaries, raw, recipes = {}, {}, []
    for method, s in sig.items():
        defects = .45*s+.45*dino+.1*stat
        quality = .5*s+.5*dino
        combined = defects.copy()
        combined[:, -1] = quality[:, -1]
        raw[method+'_quality_source'] = quality
        raw[method+'_combined'] = combined
        for protocol in ('coupled', 'separate'):
            binary = np.zeros_like(y)
            for part, (cal, held) in enumerate(calibration_splits(y)):
                if protocol == 'coupled':
                    a, rule, threshold, _ = optimize_quality_blend(y[cal], combined[cal])
                    binary[held] = enforce_quality_consistency(combined[held], a, rule) >= threshold
                    recipe = {'alpha': a, 'rule': rule, 'thresholds': threshold.tolist()}
                else:
                    recipe = fit_block_calibration(y[cal], quality[cal], defects[cal, :10])
                    binary[held] = apply_block_calibration(quality[held], defects[held, :10], recipe)
                recipes.append({'method': method, 'protocol': protocol, 'part': part,
                                'calibration_ids': ids.iloc[cal].tolist(), 'held_ids': ids.iloc[held].tolist(), 'recipe': recipe})
            key = method+'_'+protocol
            binaries[key] = binary
            if protocol == 'coupled':
                historical_key = 'near_good_siglip' if method == 'near_siglip' else 'old_siglip'
                if not np.array_equal(binary, historical[historical_key]):
                    raise ValueError('Historical coupled binary replay failed')
            elif not np.array_equal(binary[:, :10], binaries[method+'_coupled'][:, :10]):
                raise ValueError('Only quality may differ between calibration protocols')
    metrics = {key: competition_score(y, b) for key, b in binaries.items()}
    comparisons = []
    for protocol in ('coupled', 'separate'):
        a, b = binaries['old_siglip_'+protocol], binaries['near_siglip_'+protocol]
        ma, mb = metrics['old_siglip_'+protocol], metrics['near_siglip_'+protocol]
        comparisons.append({'protocol': protocol, 'delta_neargood_minus_old': mb['score']-ma['score'],
                            'quality_contribution_delta': 10*(mb['quality_f1']-ma['quality_f1']),
                            'defect_contribution_delta': 10*(mb['artefacts_f1']-ma['artefacts_f1']),
                            'conditional_bootstrap500_95': bootstrap(y, b, a, 20260907, 500)})
    sources = [args.config, __file__, c['historical_config'], c['historical_predictions'],
               'src/block_calibration.py', 'src/metrics.py', 'scripts/neargood_blend_comparison.py',
               'scripts/evaluate_image_candidate.py', 'scripts/production_text_softblend.py']
    sources += [source[k] for k in ('old_siglip', 'near_siglip', 'dino', 'stat', 'labels', 'folds')]
    result = {'complete': True, 'rows': 2996, 'metrics': metrics, 'comparisons': comparisons,
              'coupled_binary_replay_exact': True, 'defects_same_across_protocols': True,
              'quality_cells_changed_by_separation': {k: int(np.count_nonzero(binaries[k+'_separate'][:, -1] != binaries[k+'_coupled'][:, -1])) for k in sig},
              'source_sha256': {p: sha(p) for p in sources},
              'limitations': ['Reused fold2 development labels; old SigLIP epoch2 versus near-good epoch1 remains confounded.',
                             'Historical coupled rule is replayed exactly; separate rule matches the production block recipe but has fold2 calibration, not a measured LB score.']}
    np.savez_compressed(out/'binaries.npz', item_id=ids.to_numpy(str), **binaries)
    np.savez_compressed(out/'probabilities.npz', item_id=ids.to_numpy(str), **raw)
    (out/'calibration.json').write_text(json.dumps(recipes)+'\n')
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'metrics': metrics, 'comparisons': comparisons}, indent=2))


if __name__ == '__main__':
    main()
