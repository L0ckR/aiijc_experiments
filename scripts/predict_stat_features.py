"""Inference from the genuine full-data refit; never retrain or recalibrate."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry
from src.metrics import enforce_quality_consistency
from src.paths import resolve_data_root
from src.input_contracts import authoritative_test_ids, require_exact_id_coverage
from scripts.experiment_paths import model_default, model_path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--models',default=model_default('models_stat_v1'))
    ap.add_argument('--out',default='outputs/submissions/stat_full_reproduced.csv')
    ap.add_argument('--test-ids',default=None,help='explicit authoritative test ID CSV; defaults to the common resolver')
    args=ap.parse_args();models=model_path(args.models);full=models/'full_train'
    manifest=json.loads((full/'manifest.json').read_text())
    if not manifest['full_refit']:raise ValueError('Not a full-refit checkpoint')
    columns=json.loads((full/'features.json').read_text())['columns']
    frame,_,_=assemble(Path(args.data),'test')
    expected=authoritative_test_ids(args.data,resolve_data_root(args.data),args.test_ids)
    require_exact_id_coverage(frame.index,expected,name='assembled test features')
    cleaned=cleaned_geometry(frame)
    missing=[column for column in columns if column not in cleaned.columns]
    if missing:raise ValueError(f'Model requires {len(missing)} missing test feature columns')
    x=cleaned.loc[:,columns].replace([np.inf,-np.inf],np.nan).astype(float)
    p=[]
    for target in TARGET_COLUMNS:
        model=CatBoostClassifier();model.load_model(full/(target.removeprefix('OUTPUT:')+'.cbm'))
        p.append(model.predict_proba(x)[:,1])
    calibration=json.loads((models/'calibration.json').read_text())
    probabilities=enforce_quality_consistency(np.stack(p,1),calibration['quality_alpha'],calibration['quality_rule'])
    submission=pd.DataFrame((probabilities>=np.array(calibration['thresholds'])).astype(np.int8),
                            index=frame.index,columns=SUBMISSION_COLUMNS)
    submission.index.name='item_id';out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    submission.to_csv(out);print(out)


if __name__=='__main__':main()
