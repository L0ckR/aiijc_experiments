"""Four matched CatBoost models for raw-v2 versus coordinate-ordered v2 features."""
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
from scripts.stat_tail_moment_ablation_r03 import fit_preprocessing, transform
from src.tabular_pipeline import assemble, cleaned_geometry
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.metrics import competition_score, enforce_quality_consistency


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def targets(frame):
    y = frame[TARGET_COLUMNS].to_numpy(dtype='f8')
    if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Canonical targets must be binary before casting')
    return y.astype('i1')


def load_cache(path, ids, schema):
    with np.load(path, allow_pickle=False) as value:
        names = value['feature_names'].astype(str).tolist()
        x = value['features'].copy()
        if (value['item_id'].astype(str).tolist() != ids or x.shape != (3074, 487)
                or len(set(names)) != 487 or not np.isfinite(x).all()
                or value['seed'].item() != 42 or value['schema_version'].item() != schema):
            raise ValueError('Feature cache contract: ' + str(path))
        return names, x


def paired_frames(base, names, raw, canonical):
    if not set(names).issubset(base.columns) or raw.shape != canonical.shape or raw.shape[0] != len(base):
        raise ValueError('Paired feature schema mismatch')
    frames = {}
    fixed = [c for c in base if c not in names]
    for arm, x in [('raw_v2', raw), ('canonical_v2', canonical)]:
        frame = base.copy()
        frame.loc[:, names] = x
        if not frame[fixed].equals(base[fixed]):
            raise AssertionError('Unrelated geometry columns changed')
        frames[arm] = frame
    return frames, fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg['seeds'] != [42, 43] or cfg['model'] != {
        'loss_function': 'MultiLogloss', 'iterations': 300, 'depth': 6, 'learning_rate': .05,
        'l2_leaf_reg': 10, 'thread_count': 4, 'verbose': False, 'allow_writing_files': False
    }:
        raise ValueError('Fixed paired four-fit recipe required')
    out, models = Path(cfg['output']), Path(cfg['models'])
    if out.exists() or models.exists():
        raise FileExistsError('Fresh result/model paths required')
    required = {cfg[k] for k in ['raw_v2', 'canonical_v2', 'canonical_complete', 'manifest', 'labels']}
    required.update(['scripts/benchmark_canonical_stat_screen.py', 'scripts/stat_tail_moment_ablation_r03.py',
                     'src/tabular_pipeline.py', 'src/config.py', 'src/block_calibration_v2.py', 'src/metrics.py',
                     *[str(Path(cfg['data_root'])/('train_'+name+'.csv')) for name in ['features', 'topology', 'stat_v1']]])
    if not required.issubset(cfg['input_sha256']):
        raise ValueError('Required input pins missing')
    for path, expected in cfg['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input pin changed: ' + path)
    marker = json.loads(Path(cfg['canonical_complete']).read_text())
    if (marker.get('status') != 'completed' or marker.get('rows') != 3074
            or marker.get('columns') != 487 or marker.get('mode') != 'full'
            or marker.get('features_sha256') != sha(cfg['canonical_v2'])
            or marker.get('labels_read') is not False):
        raise ValueError('Canonical extraction incomplete')
    manifest = json.loads(Path(cfg['manifest']).read_text())
    ids = {k: manifest['parts'][k]['ids'] for k in ['train', 'calibration', 'screen']}
    all_ids = sum(ids.values(), [])
    if list(map(len, ids.values())) != [1553, 500, 1021] or len(set(all_ids)) != 3074:
        raise ValueError('Split overlap or wrong sizes')
    label_frame = pd.read_csv(cfg['labels'], dtype={'item_id': str}).set_index('item_id')
    if not label_frame.index.is_unique:
        raise ValueError('Duplicate labels')
    y = {k: targets(label_frame.loc[part]) for k, part in ids.items()}
    names, raw = load_cache(cfg['raw_v2'], all_ids, 'stat_global_area_v2')
    other_names, canonical = load_cache(cfg['canonical_v2'], all_ids, 'stat_canonical_v2')
    if names != other_names:
        raise ValueError('Feature column order differs')
    base = cleaned_geometry(assemble(Path(cfg['data_root']), 'train')[0]).loc[all_ids]
    if base.shape != (3074, 808):
        raise ValueError('Expected exactly 808 assembled geometry columns')
    frames, fixed = paired_frames(base, names, raw, canonical)
    if len(names) != 487 or len(fixed) != 321:
        raise ValueError('Expected 487 replaced and 321 fixed columns')
    # A common raw-train-only column mask prevents dimensionality changes between arms.
    common = fit_preprocessing(frames['raw_v2'].loc[ids['train']], [])
    out.mkdir(parents=True)
    models.mkdir(parents=True)
    saved, records = {}, []
    start = time.monotonic()
    for arm, frame in frames.items():
        prep = dict(common)
        prep['medians'] = frame.loc[ids['train'], prep['columns']].replace([np.inf, -np.inf], np.nan).median().fillna(0.).to_dict()
        prep['column_selection'] = 'Common mask from raw_v2 train1553; each arm uses its own train1553 medians'
        prep_path = models/(arm+'_preprocessing.json')
        prep_path.write_text(json.dumps(prep, indent=2)+'\n')
        x = {k: transform(frame.loc[part], prep) for k, part in ids.items()}
        for seed in cfg['seeds']:
            model = CatBoostClassifier(**cfg['model'], random_seed=seed)
            model.fit(x['train'], y['train'])
            name = arm+'_seed'+str(seed)
            model_path = models/(name+'.cbm')
            model.save_model(model_path)
            probabilities = {k: np.asarray(model.predict_proba(x[k])) for k in ['calibration', 'screen']}
            restored = CatBoostClassifier(); restored.load_model(model_path)
            restored_prep = json.loads(prep_path.read_text())
            for k, p in probabilities.items():
                if p.shape != y[k].shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                    raise ValueError('Prediction schema/range')
                replay = restored.predict_proba(transform(frame.loc[ids[k]], restored_prep))
                if not np.array_equal(p, replay):
                    raise AssertionError('Serialized replay failed')
            pcal, ps = probabilities['calibration'], probabilities['screen']
            calibration = fit_block_calibration_v2(y['calibration'], pcal, pcal[:, :10])
            binary = apply_block_calibration_v2(ps, ps[:, :10], calibration)
            qp = enforce_quality_consistency(ps.astype('f8'), calibration['quality']['alpha'], calibration['quality']['rule'])[:, -1]
            per_label = {label: {'f1': float(f1_score(y['screen'][:, j], binary[:, j], zero_division=0)),
                                 'ap_raw': float(average_precision_score(y['screen'][:, j], ps[:, j]))}
                         for j, label in enumerate(TARGET_COLUMNS)}
            record = {'arm': arm, 'seed': seed, 'columns': len(common['columns']), 'metrics': competition_score(y['screen'], binary),
                      'per_label': per_label, 'quality_ap_reconciled': float(average_precision_score(y['screen'][:, -1], qp)),
                      'calibration': calibration, 'tree_count': model.tree_count_, 'model_path': str(model_path),
                      'model_sha256': sha(model_path), 'preprocessing_path': str(prep_path), 'preprocessing_sha256': sha(prep_path),
                      'saved_model_and_preprocessing_replay_max_abs': 0.}
            records.append(record)
            saved[name+'_p_cal'] = pcal; saved[name+'_p_screen'] = ps; saved[name+'_b_screen'] = binary.astype('u1')
            (out/'partial_results.json').write_text(json.dumps({'records': records}, indent=2)+'\n')
            print(json.dumps({'arm': arm, 'seed': seed, 'score': record['metrics']['score'], 'seconds': time.monotonic()-start}), flush=True)
    np.savez_compressed(out/'predictions.npz', train_ids=np.asarray(ids['train']), cal_ids=np.asarray(ids['calibration']),
                        screen_ids=np.asarray(ids['screen']), cal_labels=y['calibration'], screen_labels=y['screen'], **saved)
    paired = []
    for seed in cfg['seeds']:
        a, b = [next(r for r in records if r['arm'] == arm and r['seed'] == seed) for arm in ['raw_v2', 'canonical_v2']]
        paired.append({'seed': seed, 'score_delta': b['metrics']['score']-a['metrics']['score'],
                       'quality_points_delta': 10*(b['metrics']['quality_f1']-a['metrics']['quality_f1']),
                       'defect_points_delta': 10*(b['metrics']['artefacts_f1']-a['metrics']['artefacts_f1'])})
    result = {'status': 'completed', 'fits': 4, 'records': records, 'paired': paired, 'seconds': time.monotonic()-start,
              'fixed_columns': fixed, 'replaced_columns': names, 'common_model_columns': common['columns'],
              'config_sha256': sha(args.config), 'input_sha256': cfg['input_sha256'],
              'predictions_sha256': sha(out/'predictions.npz'),
              'limitations': ['Reused development screen, not independent validation.',
                             'This compares ordering inside v2, not v2 versus legacy or production stack7.',
                             'Raw and canonical use identical source mesh bytes, v2 sampler, seed42, and all other features.']}
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
