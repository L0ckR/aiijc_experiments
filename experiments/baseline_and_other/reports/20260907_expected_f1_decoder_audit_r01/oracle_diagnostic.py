from pathlib import Path
import json,numpy as np
from sklearn.metrics import f1_score,precision_recall_curve
p=Path(__file__).parent;a=np.load('experiments/ensembles/reports/20260907_seed_mean_bagging_quality_dense_r01/siglip080_qwen020.npz');y=a['screen_y'][:,-1];rows=[]
for arm in ['baseline','candidate']:
 q=a[arm+'_probabilities'][500:,-1];pre,rec,t=precision_recall_curve(y,q);f=2*pre*rec/np.maximum(pre+rec,1e-15);j=int(f.argmax());rows.append({'arm':arm,'actual_quality_f1':f1_score(y,a[arm+'_binary'][:,-1]),'raw_quality_threshold_oracle_f1':float(f[j]),'oracle_minus_actual_score_units':float(10*(f[j]-f1_score(y,a[arm+'_binary'][:,-1]))),'caveat':'Raw quality ordering only; current binary includes quality consistency blend. Held oracle is descriptive and cannot be deployed.'})
(p/'oracle_diagnostic.json').write_text(json.dumps({'diagnostic_only':True,'rows':rows},indent=2));print(json.dumps(rows))
