"""Diagnostic oracle ceilings on development predictions; not achievable scores."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from scripts.compare_single_models import evaluate
from scripts.evaluate_image_candidate import calibration_splits,load_predictions

def main():
    labels=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[labels.index,'fold']
    ids=labels.index[folds==0];y=labels.loc[ids,TARGET_COLUMNS].to_numpy()
    path='models_siglip2_finetune/oof_image_fold_0.csv'
    metrics,pred=evaluate(y,load_predictions(path,ids),calibration_splits(y,None))
    base=competition_score(y,pred)['score'];records=[]
    for j,label in enumerate(TARGET_COLUMNS):
        oracle=pred.copy();oracle[:,j]=y[:,j]
        records.append({'label':label,'support':int(y[:,j].sum()),
            'false_positive':int(((pred[:,j]==1)&(y[:,j]==0)).sum()),
            'false_negative':int(((pred[:,j]==0)&(y[:,j]==1)).sum()),
            'f1':metrics['per_label_f1'][label],
            'oracle_gain':competition_score(y,oracle)['score']-base})
    records.sort(key=lambda row:row['oracle_gain'],reverse=True)
    report={'prediction_source':path,'baseline':base,'rows':len(y),'labels':records,
        'note':'Development diagnostic only. Oracle replaces one output with true labels, no quality-consistency propagation; not model predictions, not achievable validation score. Checkpoint selection used this fold.'}
    Path('reports/error_priorities_siglip.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
