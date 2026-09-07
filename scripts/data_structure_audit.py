import sys;sys.path.insert(0,".")
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS

def main():
 out=Path('experiments/ensembles/reports/20260907_data_structure_audit_r01');tr=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id');st=pd.read_csv('experiments/tabular/models/models_stat_v1/oof_geometry.csv',dtype={'item_id':str}).set_index('item_id')
 y=tr[TARGET_COLUMNS].to_numpy(); p=st.loc[tr.index,['p_'+x for x in TARGET_COLUMNS]].to_numpy(); co=(y[:,:10].T@y[:,:10]).tolist();prev=y.mean(0).tolist();ap=[average_precision_score(y[:,j],p[:,j]) for j in range(11)]
 # feature-column distribution shift: train vs test stat cache aggregate JSON-derived feature CSV unavailable; use assembled stat table audit only.
 testp=pd.read_csv('experiments/tabular/models/models_stat_v1/full_train/probabilities.csv',dtype={'item_id':str}).set_index('item_id');
 shift={c:{'train_mean_probability':float(st['p_'+c].mean()),'test_mean_probability':float(testp['p_'+c].mean()),'delta':float(testp['p_'+c].mean()-st['p_'+c].mean())} for c in TARGET_COLUMNS}
 d={'rows_train':len(tr),'rows_test':len(testp),'prevalence':dict(zip(TARGET_COLUMNS,prev)),'defect_cooccurrence_counts':co,'stat_oof_ap':dict(zip(TARGET_COLUMNS,ap)),'stat_probability_train_test_shift':shift,'directions':['Use joint defect-aware heads/calibration for frequent co-occurring defect blocks; validate on untouched folds.','Investigate quality-conditioned thresholds only with split-isolated calibration.','Largest train/test probability shifts are exploratory covariate signals, not test-label evidence.'],'caveat':'Read-only descriptive audit; OOF/stat model selection reused development labels; no test labels used.'};json.dump(d,open(out/'results.json','w'),indent=2)
if __name__=='__main__':main()
