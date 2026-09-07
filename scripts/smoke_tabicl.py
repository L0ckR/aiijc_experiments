"""Small real-data compatibility probe; no model-quality claim."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from huggingface_hub import hf_hub_download
from tabicl import TabICLClassifier
from src.tabular_pipeline import assemble,cleaned_geometry


def main():
    start=time.monotonic()
    checkpoint=hf_hub_download('jingang/TabICL-clf','tabicl-classifier-v1.1-0506.ckpt',
        revision='eaf789a9b25ee8486d6f48997ba076f850bbc30b',local_files_only=True)
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    train=manifest['parts']['train']['ids'][:128];query=manifest['parts']['calibration']['ids'][:8]
    frame,_,_=assemble(Path('data/AIC_data'),'train')
    columns=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'][:32]
    frame=cleaned_geometry(frame).loc[train+query,columns].replace([np.inf,-np.inf],np.nan)
    x=frame.fillna(frame.iloc[:len(train)].median().fillna(0)).to_numpy(np.float32)
    x=StandardScaler().fit(x[:len(train)]).transform(x)
    y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[train,'OUTPUT:quality'].to_numpy()
    assert len(np.unique(y))==2
    model=TabICLClassifier(n_estimators=1,norm_methods='none',device='cpu',n_jobs=4,
        use_amp=False,model_path=checkpoint,allow_auto_download=False,
        checkpoint_version='tabicl-classifier-v1.1-0506.ckpt',random_state=42)
    model.fit(x[:len(train)],y);p=model.predict_proba(x[len(train):])
    assert p.shape==(8,2) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    report={'checkpoint':checkpoint,'train_rows':128,'query_rows':8,'features':32,
        'seconds':time.monotonic()-start,'probability_shape':list(p.shape),
        'note':'Real-data CPU compatibility smoke, no quality metric, one estimator and no query labels used.'}
    Path('reports/tabicl_smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
