"""Recompute fixed scalar benchmark endpoints; no fitting or variant selection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metrics(y, b):
    quality = float(f1_score(y[:, -1], b[:, -1], zero_division=0))
    defects = float(f1_score(y[:, :10], b[:, :10], average='weighted', zero_division=0))
    return dict(quality_f1=quality, artefacts_f1=defects, score=10 * (quality + defects))


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'config_r02.json').read_text())
    result_path = Path(cfg['output']) / 'results.json'
    result = json.loads(result_path.read_text())
    assert result['status'] == 'completed' and result['fits'] == 2
    assert result['config_sha256'] == sha(root / 'config_r02.json')
    for path, expected in result['input_sha256'].items():
        assert sha(path) == expected, path
    pred_path = Path(cfg['output']) / 'predictions.npz'
    assert sha(pred_path) == result['predictions_sha256']
    labels = pd.read_csv(cfg['labels']).set_index('item_id')
    rows = []
    with np.load(pred_path, allow_pickle=False) as z:
        y = labels.loc[z['screen_ids'].astype(str), TARGET_COLUMNS].to_numpy('i1')
        assert np.array_equal(y, z['screen_labels'])
        for row in result['records']:
            seed = row['seed']
            raw = z[f'candidate_seed{seed}_p_screen']
            b = apply_block_calibration_v2(raw, raw[:, :10], row['calibration'])
            assert np.array_equal(b, z[f'candidate_seed{seed}_b_screen'])
            base = z[f'control_seed{seed}_b_screen']
            splice = z[f'candidate_seed{seed}_defect_only_b_screen']
            assert np.array_equal(splice[:, :10], b[:, :10])
            assert np.array_equal(splice[:, -1], base[:, -1])
            bm, full, dm = metrics(y, base), metrics(y, b), metrics(y, splice)
            for actual, expected in [(full, row['full_metrics']), (dm, row['defect_only_quality_control_metrics'])]:
                for key in expected:
                    assert abs(actual[key] - expected[key]) < 1e-12, key
            rows.append(dict(seed=seed, control=bm, full=full, defect_only=dm,
                             full_delta=full['score'] - bm['score'],
                             defect_only_delta=dm['score'] - bm['score'],
                             final_control_quality_exact=True))
    output = root / 'metric_audit.json'
    assert not output.exists()
    output.write_text(json.dumps(dict(status='passed', records=rows,
                                     verifier_sha256=sha(__file__),
                                     results_sha256=sha(result_path),
                                     predictions_sha256=sha(pred_path)), indent=2) + '\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
