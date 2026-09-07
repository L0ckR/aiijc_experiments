"""Fixed block ablation: stat10 defect predictions plus unchanged LB quality."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS, SUBMISSION_COLUMNS
from src.metrics import competition_score

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text()); out = Path(cfg['output'])
    assert not (out/'submission.csv').exists()
    base = pd.read_csv(cfg['quality_source'], dtype={'item_id': str}).set_index('item_id')
    add = pd.read_csv(cfg['defect_source'], dtype={'item_id': str}).set_index('item_id')
    assert base.index.is_unique and add.index.is_unique and set(base.index)==set(add.index) and len(base)==669
    assert base.columns.tolist()==SUBMISSION_COLUMNS and add.columns.tolist()==SUBMISSION_COLUMNS
    add = add.loc[base.index].copy(); add['quality'] = base['quality']
    assert np.isin(add.to_numpy(), [0,1]).all()
    add.to_csv(out/'submission.csv')
    with np.load(cfg['crossfit_predictions'], allow_pickle=False) as z:
        ids=z['item_id']; pred=z['stat10'].copy(); pred[:,-1]=z['baseline'][:,-1]; control=z['baseline']
    truth=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id': str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy()
    metrics=competition_score(truth,pred); baseline=competition_score(truth,control)
    np.savez_compressed(out/'crossfit_predictions.npz',item_id=ids,prediction=pred)
    hashes={cfg[k]:hashlib.sha256(Path(cfg[k]).read_bytes()).hexdigest() for k in ['quality_source','defect_source','crossfit_predictions']}
    result={'metrics':metrics,'baseline_metrics':baseline,'delta':metrics['score']-baseline['score'],
        'quality_unchanged':bool(np.array_equal(pred[:,-1],control[:,-1])),
        'changed_test_cells_vs_lb_baseline':int(np.count_nonzero(add.to_numpy()!=base.to_numpy())),
        'changed_test_objects_vs_lb_baseline':int(np.any(add.to_numpy()!=base.to_numpy(),axis=1).sum()),
        'source_sha256':hashes,'submission_sha256':hashlib.sha256((out/'submission.csv').read_bytes()).hexdigest(),
        'note':'Post-hoc block ablation on reused fold0; baseline and stat10 each fit calibration outside evaluated rows. No independent gain or LB claim.',
        'leaderboard_score':None}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
