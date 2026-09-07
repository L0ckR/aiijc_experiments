"""Unsupervised review queue, NOT automatic data/label deletion or a model feature."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner


def iqr_excess(x):
    lo,hi=np.quantile(x,[.25,.75],axis=0)
    variable=(hi-lo)>1e-9
    spread=np.where(variable,hi-lo,np.inf)
    excess=np.maximum(np.maximum((lo-x)/spread,(x-hi)/spread),0)
    return excess,lo,variable


def main():
    root=Path('data/AIC_data');out=Path('models_stat_v1')
    frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame)
    cleaner=FeatureCleaner().fit(frame);frame=cleaner.transform(frame)
    # Fitted on train only; the output is not used by selection or prediction.
    x=SimpleImputer(strategy='median').fit_transform(frame)
    detector=IsolationForest(n_estimators=200,max_samples=512,random_state=42,n_jobs=2)
    detector.fit(x);anomaly=-detector.score_samples(x)
    # Binary/rare features can have zero IQR: do not manufacture billion-IQR deviations.
    excess,lo,variable=iqr_excess(x)
    rows=[]
    for i in np.argsort(-anomaly)[:100]:
        extremes=np.argsort(-excess[i])[:5]
        rows.append({'item_id':frame.index[i],'isolation_anomaly':float(anomaly[i]),
                     'features_outside_3iqr':int((excess[i]>3).sum()),
                     'zero_iqr_features_differing_from_median':int(((x[i]!=lo)&~variable).sum()),
                     'largest_iqr_deviations':json.dumps({frame.columns[j]:round(float(excess[i,j]),2) for j in extremes})})
    pd.DataFrame(rows).to_csv(out/'outlier_review.csv',index=False)
    print('Saved 100 candidates for manual review. No records removed or labels changed.')


if __name__=='__main__':main()
