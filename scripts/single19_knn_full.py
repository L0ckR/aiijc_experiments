"""Deterministic train-only full SigLIP + geometry kNN compact gate."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,f1_score
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.screen_knn import unit,vote


def describe(y,p,a,r,t):
    pred=enforce_quality_consistency(p,a,r)>=t
    return {**competition_score(y,pred),'quality_ap':float(average_precision_score(y[:,-1],p[:,-1])),
            'defects_weighted_ap':float(average_precision_score(y[:,:-1],p[:,:-1],average='weighted')),
            'per_label':{label:{'f1':float(f1_score(y[:,i],pred[:,i],zero_division=0)),
                                'ap':float(average_precision_score(y[:,i],p[:,i]))} for i,label in enumerate(TARGET_COLUMNS)}}


def main():
    start=time.monotonic();out=Path('reports/single19_knn_full');out.mkdir(exist_ok=False)
    source=Path('reports/siglip_quality_rank_control/manifest.json');manifest=json.loads(source.read_text())
    parts=[manifest['parts'][k]['ids'] for k in ('train','calibration','screen')];ids=sum(parts,[])
    assert list(map(len,parts))==[1553,500,1021] and len(set(ids))==len(ids)
    n,c=1553,500;tr=np.arange(n);cal=np.arange(n,n+c);screen=np.arange(n+c,len(ids))
    protocol={'parts':manifest['parts'],'grid':{'k':[10,40],'temperature':[.07,.2]},'PCA':{'n_components':128,'whiten':False,'random_state':42},
              'representation':'standardized mean/max/std full2304 -> PCA128 -> unit; selected train-standardized geometry -> unit; concatenate /sqrt2',
              'selection':'maximize calibration competition_score; first wins ties; screen forbidden for tuning',
              'criterion':'candidate screen >= mean neural controls + .15 and qualityAP >= mean neural controls',
              'manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'deterministic':True,'threads':2}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    cache=Path('data/siglip2_so400m384');cacheids=pd.read_csv(cache/'train_ids.csv').item_id;positions=pd.Index(cacheids).get_indexer(ids)
    assert (positions>=0).all() and cacheids.is_unique
    views=np.array(np.load(cache/'train.npy',mmap_mode='r')[positions],dtype=np.float32)
    assert views.shape==(3074,6,2304) and np.isfinite(views).all()
    labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
    folds=pd.read_csv('models/folds.csv').set_index('item_id').loc[ids,'fold'].to_numpy();assert (folds[tr]==2).all() and (folds[n:]==1).all()
    pooled=np.concatenate([views.mean(1),views.max(1),views.std(1)],axis=1)
    scaler=StandardScaler().fit(pooled[tr]);z=scaler.transform(pooled)
    pca=PCA(n_components=128,svd_solver='randomized',random_state=42).fit(z[tr]);visual=unit(pca.transform(z))
    frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[ids]
    cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
    g=frame.fillna(median).to_numpy(np.float32);mean=g[tr].mean(0);std=g[tr].std(0).clip(1e-6);g=np.clip((g-mean)/std,-10,10)
    selected=set(json.loads(Path('models_stat_v1/selection.json').read_text())['columns']);g*=np.array([k in selected for k in cleaner.columns])
    x=np.concatenate([visual,unit(g)],axis=1)/np.sqrt(2)
    best=None;grid=[]
    for k in (10,40):
        for temp in (.07,.2):
            p=vote(x[tr],y[tr],x[cal],k,temp);a,r,t,m=optimize_quality_blend(y[cal],p)
            row={'k':k,'temperature':temp,'calibration':m};grid.append(row)
            if best is None or m['score']>best[0]:best=(m['score'],k,temp,a,r,t,p)
    _,k,temp,a,r,t,pc=best
    # Selection is persisted before screen predictions are evaluated.
    (out/'selection.json').write_text(json.dumps({'grid':grid,'selected':{'k':k,'temperature':temp,'alpha':a,'rule':r,'thresholds':t.tolist()}},indent=2))
    ps=vote(x[tr],y[tr],x[screen],k,temp);candidate=describe(y[screen],ps,a,r,t)
    np.savez_compressed(out/'candidate.npz',calibration=pc,screen=ps,alpha=a,rule=r,thresholds=t,ids=np.array(ids))
    old=unit(unit(views[...,:1152]).mean(1));bp=vote(old[tr],y[tr],old[n:],20,.07);ba,br,bt,_=optimize_quality_blend(y[cal],bp[:c]);baseline=describe(y[screen],bp[c:],ba,br,bt)
    np.savez_compressed(out/'simple_knn.npz',calibration=bp[:c],screen=bp[c:],alpha=ba,rule=br,thresholds=bt)
    neural=[];preds=[]
    for seed in (42,43):
        saved=np.load(f'reports/single19_view_pool/zero/selected_{seed}.npz');assert np.array_equal(saved['ids'],ids)
        pp=saved['probabilities'][screen];aa=float(saved['alpha']);rr=str(saved['rule']);tt=saved['thresholds'];neural.append(describe(y[screen],pp,aa,rr,tt));preds.append(enforce_quality_consistency(pp,aa,rr)>=tt)
    cp=enforce_quality_consistency(ps,a,r)>=t;rng=np.random.default_rng(193);deltas=[]
    for _ in range(500):
        ix=rng.integers(0,len(screen),len(screen));deltas.append(competition_score(y[screen][ix],cp[ix])['score']-np.mean([competition_score(y[screen][ix],p[ix])['score'] for p in preds]))
    delta=candidate['score']-np.mean([m['score'] for m in neural]);apdelta=candidate['quality_ap']-np.mean([m['quality_ap'] for m in neural])
    import joblib
    joblib.dump({'scaler':scaler,'pca':pca,'cleaner':cleaner,'median':median,'geometry_mean':mean,'geometry_std':std,'geometry_selected':selected,'bank':x[tr],'labels':y[tr],'k':k,'temperature':temp,'alpha':a,'rule':r,'thresholds':t},out/'model.joblib')
    result={'candidate':candidate,'simple_knn_exact_ids':baseline,'neural_metric_controls':neural,'delta_vs_mean_neural':float(delta),'quality_ap_delta':float(apdelta),'paired_bootstrap_95':np.quantile(deltas,[.025,.975]).tolist(),'promote':bool(delta>=.15 and apdelta>=0),'pca_train_explained_variance':float(pca.explained_variance_ratio_.sum()),'seconds':time.monotonic()-start,'note':'One deterministic nearest-neighbor model; no prediction ensemble. Bootstrap references average scores of separate neural controls, not blended probabilities. Reused development screen.'}
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
