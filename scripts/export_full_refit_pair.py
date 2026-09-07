"""Export strict platform CSVs only from completed full-data refits."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import enforce_quality_consistency


def validate_submission(frame, expected_ids):
    if list(frame.columns)!=['item_id',*SUBMISSION_COLUMNS]:raise ValueError('Incorrect platform columns')
    if not frame.item_id.is_unique or set(frame.item_id)!=set(expected_ids):raise ValueError('Incorrect test coverage')
    if not np.isin(frame[SUBMISSION_COLUMNS].to_numpy(),[0,1]).all():raise ValueError('Nonbinary submission')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--siglip',default='outputs/full_refit/siglip/result')
    ap.add_argument('--dino',default='outputs/full_refit/dino/result')
    ap.add_argument('--calibration',default='outputs/full_refit/calibration.json')
    ap.add_argument('--output',default='output/spreadsheet/full_refit');args=ap.parse_args()
    calibration=json.loads(Path(args.calibration).read_text());arrays=[];sources={};ids=None
    with np.load(Path(args.siglip).parent/'training.npz',allow_pickle=False) as bundle:
        expected_ids=bundle['test_ids'].tolist()
    if len(expected_ids)!=669 or len(set(expected_ids))!=669:raise ValueError('Invalid authoritative test IDs')
    for folder in [Path(args.siglip),Path(args.dino)]:
        done=json.loads((folder/'complete.json').read_text())
        if done['full_refit'] is not True or done['rows']!=8964 or done['test_rows']!=669:raise ValueError('Full refit not complete')
        path=folder/'probabilities.csv';frame=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id')
        if ids is None:ids=frame.index.sort_values()
        if not frame.index.is_unique or set(frame.index)!=set(expected_ids) or len(ids)!=669:raise ValueError('Prediction IDs differ')
        p=frame.loc[ids,['p_'+c for c in TARGET_COLUMNS]].to_numpy()
        if p.shape!=(669,11) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probabilities')
        arrays.append(p);sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh final output required')
    out.mkdir(parents=True)
    for name,recipe in calibration['recipes'].items():
        w=recipe['siglip_weight'];raw=w*arrays[0]+(1-w)*arrays[1]
        p=enforce_quality_consistency(raw,recipe['alpha'],recipe['rule'])
        frame=pd.DataFrame((p>=recipe['thresholds']).astype(np.int8),columns=SUBMISSION_COLUMNS)
        frame.insert(0,'item_id',ids);validate_submission(frame,ids)
        path=out/f'submission_{name}.csv';frame.to_csv(path,index=False)
        reread=pd.read_csv(path,dtype={'item_id':str});validate_submission(reread,ids)
        (out/f'{name}.manifest.json').write_text(json.dumps({'recipe':recipe,'sources':sources,
            'rows':669,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'leaderboard_score':None},indent=2))
        print(path,flush=True)


if __name__=='__main__':main()
