"""Export existing near-good probabilities with explicit quality/defect blocks."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_neargood_fixed_blend import load
from src.block_calibration import apply_block_calibration, fit_block_calibration
from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg['output'])
    if (out/'results.json').exists():
        raise FileExistsError('Fresh output required')
    prior = json.loads(Path(cfg['source_config']).read_text())
    source = prior['sources']
    folds = pd.read_csv(source['folds'], dtype={'item_id': str}).set_index('item_id')
    ids = pd.read_csv(source['near_oof'], dtype={'item_id': str}).item_id
    if len(ids) != 2996 or not ids.is_unique or set(ids) != set(folds.index[folds.fold == 2]):
        raise ValueError('Calibration requires exact fold2')
    labels = pd.read_csv(source['labels'], dtype={'item_id': str}).set_index('item_id')
    y = labels.loc[ids, TARGET_COLUMNS].to_numpy(np.int8)
    test = pd.read_csv(source['test_ids'], dtype={'item_id': str}).item_id
    if len(test) != 669 or not test.is_unique or set(test) & set(labels.index):
        raise ValueError('Test ID contract')
    tensors = {}
    for stage, selected in [('oof', ids), ('test', test)]:
        near, dino, stat = [load(source[name+'_'+stage], selected, exact=stage == 'test' or name == 'near')
                            for name in ('near', 'dino', 'stat')]
        tensors[stage] = {'quality': .5*near+.5*dino, 'defects': (.45*near+.45*dino+.1*stat)[:, :10]}
    recipe = fit_block_calibration(y, tensors['oof']['quality'], tensors['oof']['defects'])
    binary = apply_block_calibration(tensors['test']['quality'], tensors['test']['defects'], recipe)
    best = pd.read_csv(cfg['best_submission'], dtype={'item_id': str}).set_index('item_id')
    previous = pd.read_csv(cfg['previous_coupled_submission'], dtype={'item_id': str}).set_index('item_id')
    for frame in (best, previous):
        if not frame.index.is_unique or set(frame.index) != set(test) or list(frame.columns) != SUBMISSION_COLUMNS:
            raise ValueError('Reference submission contract')
    best, previous = best.loc[test], previous.loc[test]
    if not np.array_equal(binary[:, :10], previous.to_numpy()[:, :10]):
        raise ValueError('Separating calibration must preserve previous near-good defect decisions')
    quality_only = best.to_numpy(np.int8).copy()
    quality_only[:, -1] = binary[:, -1]
    artifacts = []
    for name, values in [('submission_neargood_separate.csv', binary), ('submission_neargood_quality_only.csv', quality_only)]:
        if values.shape != (669, 11) or not np.isin(values, [0, 1]).all():
            raise ValueError('Submission binary contract')
        frame = pd.DataFrame(values, index=pd.Index(test, name='item_id'), columns=SUBMISSION_COLUMNS)
        frame.to_csv(out/name)
        artifacts.append({'file': str(out/name), 'sha256': sha(out/name),
                          'changed_cells_vs_best': int(np.count_nonzero(values != best.to_numpy())),
                          'changed_objects_vs_best': int(np.any(values != best.to_numpy(), axis=1).sum()),
                          'quality_changes_vs_best': int(np.count_nonzero(values[:, -1] != best.to_numpy()[:, -1])),
                          'defect_changes_vs_best': int(np.count_nonzero(values[:, :10] != best.to_numpy()[:, :10]))})
    np.savez_compressed(out/'block_probabilities.npz', calibration_ids=ids.to_numpy(str), test_ids=test.to_numpy(str),
                        quality_calibration=tensors['oof']['quality'], defect_calibration=tensors['oof']['defects'],
                        quality_test=tensors['test']['quality'], defect_test=tensors['test']['defects'])
    paths = [args.config, __file__, cfg['source_config'], cfg['best_submission'], cfg['previous_coupled_submission'],
             'scripts/export_neargood_fixed_blend.py', 'src/block_calibration.py', 'src/metrics.py']+list(source.values())
    result = {'complete': True, 'test_rows': 669, 'calibration_rows': 2996, 'calibration_fold': 2,
              'recipe': recipe, 'submissions': artifacts, 'source_sha256': {p: sha(p) for p in paths},
              'quality_only_defects_exact_best': bool(np.array_equal(quality_only[:, :10], best.to_numpy()[:, :10])),
              'full_defects_exact_previous_coupled': True,
              'note': 'Exploratory candidates from existing fold2 near-good model. No new training, no fitted calibration score reported, no LB upload or claim. Local fold2 evidence mixes old epoch2 and near-good epoch1; OOF/test model transfer remains unproven.'}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(artifacts, indent=2))


if __name__ == '__main__':
    main()
