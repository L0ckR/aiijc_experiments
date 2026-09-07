"""Isolate replacement of DINO test probabilities with all stack parameters fixed."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.refit_strong_same_label_stack import load_sources, digest
import numpy as np
import pandas as pd
import joblib
from src.config import TARGET_COLUMNS
from src.metrics import enforce_quality_consistency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg['output'])
    if (out / 'results.json').exists():
        raise FileExistsError('Fresh replay required')
    prior = json.loads(Path(cfg['prior_config']).read_text())
    ids = pd.read_csv(prior['test_ids'], usecols=['item_id']).item_id.to_numpy(str)
    recipe = json.loads(Path(cfg['calibration']).read_text())
    models = [joblib.load(Path(prior['models']) / f'target_{j:02d}.joblib') for j in range(11)]
    header = ['item_id'] + [c.removeprefix('OUTPUT:') for c in TARGET_COLUMNS]
    old = pd.read_csv(cfg['old_submission'])
    assert old.columns.tolist() == header and old.item_id.tolist() == ids.tolist()
    rows = {}
    for variant in ['control', 'new_dino']:
        sources = list(prior['test_sources'])
        if variant == 'new_dino':
            sources[1] = cfg['new_dino']
        x = load_sources(sources, ids)
        probabilities = np.column_stack([m.predict_proba(x[:, j, :])[:, 1] for j, m in enumerate(models)])
        binary = (enforce_quality_consistency(probabilities, recipe['alpha'], recipe['rule']) >= np.array(recipe['thresholds'])).astype(np.int8)
        if variant == 'control':
            if not np.array_equal(binary, old.iloc[:, 1:].to_numpy()):
                raise ValueError('Old stack replay mismatch')
        else:
            pd.DataFrame(binary, index=pd.Index(ids, name='item_id'), columns=header[1:]).to_csv(out / 'submission.csv')
            pd.DataFrame(probabilities, index=pd.Index(ids, name='item_id'), columns=['p_' + c for c in TARGET_COLUMNS]).to_csv(out / 'probabilities.csv')
            difference = binary != old.iloc[:, 1:].to_numpy()
            rows = {'changed_objects_vs_old_stack': int(difference.any(1).sum()), 'changed_cells_vs_old_stack': int(difference.sum()), 'changed_quality_vs_old_stack': int(difference[:, -1].sum())}
    files = prior['test_sources'] + [cfg[k] for k in ['new_dino', 'prior_config', 'calibration', 'old_submission']] + [args.config, __file__]
    result = {'status': 'completed_exploratory_inference', 'rows': len(ids), 'old_stack_exact_replay': True, 'old_siglip_unchanged': True, 'metamodel_and_calibration_unchanged': True, 'independent_validation_score': None, 'leaderboard_score': None, **rows, 'source_sha256': {p: digest(p) for p in files}, 'submission_sha256': digest(out / 'submission.csv')}
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
