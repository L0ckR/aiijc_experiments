"""Fixed algebraic quality decomposition; no calibration, fitting, ranking or score."""
import argparse,hashlib,itertools,json,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import apply_block_calibration_v2,validate_recipe
from src.metrics import enforce_quality_consistency

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def factorial_quality(p0,p1,r0,r1):
    """Factors: raw quality, raw ten defects, (alpha,rule), quality threshold."""
    arrays=[np.asarray(p0,np.float64),np.asarray(p1,np.float64)]
    recipes=[validate_recipe(r0),validate_recipe(r1)]
    output={}
    for bits in itertools.product((0,1),repeat=4):
        q,d,r,t=bits
        p=arrays[d].copy();p[:,-1]=arrays[q][:,-1]
        recipe=recipes[r]['quality'];threshold=recipes[t]['quality']['threshold']
        adjusted=enforce_quality_consistency(p,recipe['alpha'],recipe['rule'])[:,-1]
        output[''.join(map(str,bits))]=(adjusted,adjusted-threshold,(adjusted>=threshold).astype(np.int8))
    return output

def run(c,path):
    out=Path(c['output']);assert not out.exists()
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    assert c['seeds']==[42,43] and c['factors']==['raw_quality','raw_defects10','alpha_rule','quality_threshold']
    prepared=[]
    for seed in c['seeds']:
        pair=[]
        for depth in (4,12):
            with np.load(Path(c['predictions'])/f'depth{depth}_seed{seed}_predictions.npz',allow_pickle=False) as z:
                ids=z['item_id'].astype(str);p=z['probability'].copy();b=z['prediction'].copy()
            recipe=validate_recipe(json.loads((Path(c['calibrations'])/f'depth{depth}_seed{seed}_calibration.json').read_text()))
            assert len(ids)==5890 and len(set(ids))==5890 and p.shape==b.shape==(5890,11)
            assert np.isfinite(p).all() and np.array_equal(apply_block_calibration_v2(p,p[:,:10],recipe),b)
            pair.append((ids,p,b,recipe))
        assert np.array_equal(pair[0][0],pair[1][0])
        cf=factorial_quality(pair[0][1],pair[1][1],pair[0][3],pair[1][3])
        assert np.array_equal(cf['0000'][2],pair[0][2][:,-1]) and np.array_equal(cf['1111'][2],pair[1][2][:,-1])
        prepared.append((seed,pair,cf))
    # Existing labels used only after exact saved-binary reconstruction, for fixed cohort membership.
    labels=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');assert labels.index.is_unique
    out.mkdir(parents=True);records=[]
    for seed,pair,cf in prepared:
        ids,p0,b0,r0=pair[0];_,p1,b1,r1=pair[1]
        y=labels.loc[ids,TARGET_COLUMNS].to_numpy();assert np.isin(y,[0,1]).all()
        lost=(y[:,-1]==1)&(b0[:,-1]==1)&(b1[:,-1]==0)
        assert int(lost.sum())==c['expected_lost'][str(seed)]
        columns={'item_id':ids[lost],'raw_quality_4':p0[lost,-1],'raw_quality_12':p1[lost,-1]}
        for key,(adj,margin,bits) in cf.items():
            columns['adjusted_'+key]=adj[lost];columns['margin_'+key]=margin[lost];columns['binary_'+key]=bits[lost]
        for rule in ('product','max'):
            for depth,p in ((4,p0),(12,p1)):
                columns[f'no_defect_{rule}_{depth}']=enforce_quality_consistency(p.astype(np.float64),0.,rule)[lost,-1]
        defect_records=[]
        for j,label in enumerate(TARGET_COLUMNS[:10]):
            name=label.removeprefix('OUTPUT:');a=p0[lost,j];b=p1[lost,j]
            t0=r0['defects']['thresholds'][j];t1=r1['defects']['thresholds'][j]
            columns[name+'_p4']=a;columns[name+'_p12']=b
            for depth,p in ((4,a),(12,b)):
                for td,t in ((4,t0),(12,t1)):columns[f'{name}_p{depth}_threshold{td}']=(p>=t).astype(np.int8)
            old=b0[lost,j];new=b1[lost,j]
            defect_records.append({'label':label,'threshold4':t0,'threshold12':t1,'mean_p4':float(a.mean()),'mean_p12':float(b.mean()),'mean_delta':float((b.astype(float)-a).mean()),'negative_to_positive':int(((old==0)&(new==1)).sum()),'positive_to_negative':int(((old==1)&(new==0)).sum()),'positive4':int(old.sum()),'positive12':int(new.sum())})
        pd.DataFrame(columns).to_csv(out/f'lost_good_seed{seed}.csv',index=False)
        records.append({'seed':seed,'lost_good_rows':int(lost.sum()),'recipe4':r0,'recipe12':r1,'factorial_good_counts_on_lost':{k:int(v[2][lost].sum()) for k,v in cf.items()},'factorial_mean_margin_on_lost':{k:float(v[1][lost].mean()) for k,v in cf.items()},'all10_defects':defect_records,'raw_quality_mean_delta':float((p1[lost,-1].astype(float)-p0[lost,-1]).mean()),'exact_endpoints':True})
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    result={'status':'completed','finished_at':datetime.now(timezone.utc).isoformat(),'records':records,'factors':c['factors'],'source_sha256':sha(__file__),'config_sha256':sha(path),'input_sha256':c['input_sha256'],'limitations':'Posthoc outcome-selected lost-good cohorts; substitutions are algebraic, not interventions/refits or causal attribution. All16 combinations fixed in advance; no chosen threshold or candidate. Defect binary thresholds never enter quality consistency; its input is all10 raw probabilities.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();run(json.loads(Path(args.config).read_text()),args.config)
