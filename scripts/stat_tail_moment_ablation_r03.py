"""Four fixed MultiLogloss fits testing name-based removal of tail moments."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score
from src.tabular_pipeline import assemble, cleaned_geometry, FeatureCleaner
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.metrics import competition_score, enforce_quality_consistency
from src.config import TARGET_COLUMNS


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit_preprocessing(frame, excluded_suffixes):
    eligible = [c for c in frame if not c.endswith(tuple(excluded_suffixes))]
    cleaner = FeatureCleaner().fit(frame[eligible])
    medians = cleaner.transform(frame).median().fillna(0.)
    return {'columns': cleaner.columns, 'dropped': cleaner.dropped,
            'excluded_by_name': [c for c in frame if c not in eligible],
            'medians': medians.to_dict(), 'fit_ids': frame.index.astype(str).tolist()}


def transform(frame, recipe):
    values = frame[recipe['columns']].replace([np.inf, -np.inf], np.nan)
    result = values.fillna(pd.Series(recipe['medians'])).to_numpy('f4')
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite cleaned features')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out, models = Path(cfg['output']), Path(cfg['models'])
    if out.exists() or models.exists():
        raise FileExistsError('Fresh paths required')
    if cfg['seeds'] != [42, 43] or cfg['model']['loss_function'] != 'MultiLogloss':
        raise ValueError('Fixed four-fit contract')
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input pin mismatch: ' + path)
    manifest = json.loads(Path(cfg['manifest']).read_text())
    parts = {k: manifest['parts'][k]['ids'] for k in ['train', 'calibration', 'screen']}
    if list(map(len, parts.values())) != [1553, 500, 1021] or len(set(sum(parts.values(), []))) != 3074:
        raise ValueError('Unexpected or overlapping split')
    labels = pd.read_csv(Path(cfg['data_root'])/'train.csv', dtype={'item_id': str}).set_index('item_id')
    if not labels.index.is_unique:
        raise ValueError('Duplicate labels')
    frame = cleaned_geometry(assemble(Path(cfg['data_root']), 'train')[0])
    y = {k: labels.loc[ids, TARGET_COLUMNS].to_numpy('i1') for k, ids in parts.items()}
    if not all(np.isin(v, [0, 1]).all() for v in y.values()):
        raise ValueError('Nonbinary labels')
    out.mkdir(parents=True)
    models.mkdir(parents=True)
    records, saved = [], {}
    started = time.monotonic()
    for arm, suffixes in cfg['arms'].items():
        prep = fit_preprocessing(frame.loc[parts['train']], suffixes)
        prep_path = models / (arm + '_preprocessing.json')
        prep_path.write_text(json.dumps(prep, indent=2) + '\n')
        x = {k: transform(frame.loc[ids], prep) for k, ids in parts.items()}
        for seed in cfg['seeds']:
            model = CatBoostClassifier(**cfg['model'], random_seed=seed)
            model.fit(x['train'], y['train'])
            name = arm + '_seed' + str(seed)
            model_path = models / (name + '.cbm')
            model.save_model(model_path)
            probabilities = {k: np.asarray(model.predict_proba(x[k])) for k in ['calibration', 'screen']}
            restored = CatBoostClassifier()
            restored.load_model(model_path)
            restored_prep = json.loads(prep_path.read_text())
            for k, original in probabilities.items():
                replay = restored.predict_proba(transform(frame.loc[parts[k]], restored_prep))
                if not np.array_equal(original, replay):
                    raise AssertionError('Saved model/preprocessing replay failed')
                if original.shape != y[k].shape or not np.isfinite(original).all():
                    raise ValueError('Invalid probability schema')
            recipe = fit_block_calibration_v2(y['calibration'], probabilities['calibration'], probabilities['calibration'][:, :10])
            raw = probabilities['screen']
            binary = apply_block_calibration_v2(raw, raw[:, :10], recipe)
            adjusted = enforce_quality_consistency(raw.astype('f8'), recipe['quality']['alpha'], recipe['quality']['rule'])[:, -1]
            per_label = {label: {'f1': float(f1_score(y['screen'][:, j], binary[:, j], zero_division=0)),
                                 'ap_raw': float(average_precision_score(y['screen'][:, j], raw[:, j]))}
                         for j, label in enumerate(TARGET_COLUMNS)}
            record = {'arm': arm, 'seed': seed, 'columns': len(prep['columns']),
                      'excluded_by_name': prep['excluded_by_name'], 'metrics': competition_score(y['screen'], binary),
                      'per_label': per_label, 'quality_ap_reconciled': float(average_precision_score(y['screen'][:, -1], adjusted)),
                      'calibration': recipe, 'model_path': str(model_path), 'model_sha256': sha(model_path),
                      'preprocessing_path': str(prep_path), 'preprocessing_sha256': sha(prep_path),
                      'saved_model_and_preprocessing_replay_max_abs': 0., 'tree_count': model.tree_count_,
                      'train_ids_sha256': hashlib.sha256('\n'.join(parts['train']).encode()).hexdigest()}
            records.append(record)
            saved[name + '_p_cal'] = probabilities['calibration']
            saved[name + '_p_screen'] = raw
            saved[name + '_b_screen'] = binary.astype('u1')
            (out/'partial_results.json').write_text(json.dumps({'records': records}, indent=2) + '\n')
            print(json.dumps({'arm': arm, 'seed': seed, 'score': record['metrics']['score'], 'seconds': time.monotonic()-started}), flush=True)
    np.savez_compressed(out/'predictions.npz', train_ids=np.asarray(parts['train']), cal_ids=np.asarray(parts['calibration']),
                        screen_ids=np.asarray(parts['screen']), cal_labels=y['calibration'], screen_labels=y['screen'], **saved)
    paired = []
    for seed in cfg['seeds']:
        baseline, candidate = [next(r for r in records if r['arm'] == arm and r['seed'] == seed) for arm in cfg['arms']]
        paired.append({'seed': seed, 'score_delta': candidate['metrics']['score'] - baseline['metrics']['score'],
                       'quality_points_delta': 10*(candidate['metrics']['quality_f1']-baseline['metrics']['quality_f1']),
                       'defect_points_delta': 10*(candidate['metrics']['artefacts_f1']-baseline['metrics']['artefacts_f1'])})
    result = {'status': 'completed', 'fits': 4, 'records': records, 'paired': paired,
              'seconds': time.monotonic()-started, 'config_sha256': sha(args.config), 'input_sha256': cfg['input_sha256'],
              'predictions_sha256': sha(out/'predictions.npz'),
              'limitations': ['Reused development screen; not independent validation.',
                              'New matched MultiLogloss comparator, not production per-label CatBoost or stack7.',
                              'Name-based removal does not prove remaining features are permutation invariant.']}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
