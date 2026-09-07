"""Reproduce raw CatBoost fold-averaged probabilities, including optional topology."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from src.config import TARGET_COLUMNS
from src.paths import build_file_index, resolve_data_root, resolve_split_dir
from scripts.experiment_paths import model_default, model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/AIC_data')
    parser.add_argument('--models', default=model_default('models'))
    parser.add_argument('--out', default='outputs/geometry_probabilities.csv')
    args = parser.parse_args()
    root, models = resolve_data_root(args.data), model_path(args.models)
    metadata = json.loads((models/'catboost.json').read_text())
    frame = pd.read_csv(root/'test_features.csv', dtype={'item_id':str})
    if metadata.get('extra_features'):
        extra = pd.read_csv(root/f"test_{metadata['extra_features']}.csv", dtype={'item_id':str})
        if set(frame.item_id) != set(extra.item_id):
            raise ValueError('Incomplete extra test features')
        extra = extra.drop(columns=[c for c in extra if c.endswith('_error')],errors='ignore')
        frame = frame.merge(extra,on='item_id',validate='one_to_one')
    ids = sorted(build_file_index(resolve_split_dir(root,'test'),'.png'))
    if not frame.item_id.is_unique or set(frame.item_id) != set(ids):
        raise ValueError('Test feature IDs mismatch')
    x = frame.set_index('item_id').loc[ids,metadata['feature_names']].replace([np.inf,-np.inf],0).fillna(0)
    fold_predictions = []
    for directory in sorted((models/'catboost').glob('fold_*')):
        prediction = np.zeros((len(ids),len(TARGET_COLUMNS)),dtype=np.float32)
        for j,label in enumerate(TARGET_COLUMNS):
            model = CatBoostClassifier()
            model.load_model(directory/f"{label.removeprefix('OUTPUT:')}.cbm")
            prediction[:,j] = model.predict_proba(x)[:,1]
        fold_predictions.append(prediction)
    if not fold_predictions:
        raise FileNotFoundError('No CatBoost fold checkpoints')
    frame = pd.DataFrame(np.mean(fold_predictions,axis=0),columns=[f'p_{c}' for c in TARGET_COLUMNS])
    frame.insert(0,'item_id',ids)
    output = Path(args.out); output.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output,index=False)
    print(f'Wrote {len(frame)} rows from {len(fold_predictions)} folds: {output}')


if __name__ == '__main__':
    main()
