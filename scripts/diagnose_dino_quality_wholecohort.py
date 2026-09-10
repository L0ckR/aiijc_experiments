"""Additive whole-cohort denominators for fixed16 algebraic substitutions."""
import argparse,json,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.diagnose_dino_quality_components import factorial_quality,sha
from src.block_calibration_v2 import apply_block_calibration_v2,validate_recipe
from src.config import TARGET_COLUMNS

def confusion(y,b):
    y=np.asarray(y);b=np.asarray(b)
    assert y.shape==b.shape and np.isin(y,[0,1]).all() and np.isin(b,[0,1]).all()
    tp=int(((y==1)&(b==1)).sum());fp=int(((y==0)&(b==1)).sum());fn=int(((y==1)&(b==0)).sum());tn=int(((y==0)&(b==0)).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)

def run(c,path):
    out=Path(c['output']);assert not out.exists()
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    parent=json.loads(Path(c['parent_config']).read_text());assert parent['seeds']==[42,43]
    prepared=[]
    for seed in parent['seeds']:
        pair=[]
        for depth in (4,12):
            with np.load(Path(parent['predictions'])/f'depth{depth}_seed{seed}_predictions.npz',allow_pickle=False) as z:
                ids=z['item_id'].astype(str);p=z['probability'].copy();b=z['prediction'].copy()
            recipe=validate_recipe(json.loads((Path(parent['calibrations'])/f'depth{depth}_seed{seed}_calibration.json').read_text()))
            assert len(ids)==5890 and len(set(ids))==5890 and p.shape==b.shape==(5890,11)
            assert np.array_equal(apply_block_calibration_v2(p,p[:,:10],recipe),b)
            pair.append((ids,p,b,recipe))
        assert np.array_equal(pair[0][0],pair[1][0])
        cf=factorial_quality(pair[0][1],pair[1][1],pair[0][3],pair[1][3])
        assert np.array_equal(cf['0000'][2],pair[0][2][:,-1]) and np.array_equal(cf['1111'][2],pair[1][2][:,-1])
        prepared.append((seed,pair[0][0],cf))
    labels=pd.read_csv(parent['labels'],dtype={'item_id':str}).set_index('item_id');assert labels.index.is_unique
    rows=[]
    for seed,ids,cf in prepared:
        y=labels.loc[ids,TARGET_COLUMNS[-1]].to_numpy()
        assert int((y==1).sum())==c['good_rows']==901 and int((y==0).sum())==c['bad_rows']==4989
        for key,(_,_,b) in cf.items():rows.append({'seed':seed,'combination':key,**confusion(y,b)})
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'all16_confusion.csv',index=False)
    result={'status':'completed','finished_at':datetime.now(timezone.utc).isoformat(),'good_rows':901,'bad_rows':4989,'records':rows,'factors':parent['factors'],'source_sha256':sha(__file__),'config_sha256':sha(path),'input_sha256':c['input_sha256'],'no_fitting_or_selection':True,'exact_saved_binary_endpoints':True,'limitations':'Same reused5890 cohort; all16 diagnostic algebraic substitutions, not a candidate search or causal attribution. No contest score, ranking, calibration fit or selected optimum.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();run(json.loads(Path(a.config).read_text()),a.config)
