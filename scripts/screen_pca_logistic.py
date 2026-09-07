"""Train-only PCA plus independent regularized logistic label outputs."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVC
from sklearn.multioutput import ClassifierChain
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from src.config import TARGET_COLUMNS
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score

def image_features(views, train_count, components=128):
    """Fit representation transforms on training rows only; zero disables PCA."""
    if components < 0 or not 1 <= train_count <= len(views):
        raise ValueError('Invalid PCA size or training count')
    if views.ndim != 3 or not np.isfinite(views).all():
        raise ValueError('Expected finite object/view/feature array')
    x=np.concatenate([views.mean(1),views.max(1),views.std(1,ddof=1)],1)
    x=StandardScaler().fit(x[:train_count]).transform(x)
    if components == 0:
        return x, None
    if components > min(train_count,x.shape[1]):
        raise ValueError('PCA dimension exceeds training matrix rank bound')
    pca=PCA(n_components=components,svd_solver='randomized',random_state=42).fit(x[:train_count])
    z=pca.transform(x)
    return StandardScaler().fit(z[:train_count]).transform(z),float(pca.explained_variance_ratio_.sum())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--model',choices=['logistic','kernel-ridge','catboost','tabicl','svm','chain'],default='logistic')
    ap.add_argument('--pca-components',type=int,default=128,help='Zero keeps all pooled pretrained dimensions')
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    start=time.monotonic();cache=Path(args.cache)
    from src.pretrained_policy import require_open_weights
    require_open_weights(json.loads((cache/'config.json').read_text())['backbone'])
    manifest=json.loads(Path('reports/feature_screen_v1/manifest.json').read_text())
    parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']]
    flat=sum(parts,[]);n=len(parts[0]);c=len(parts[1])
    if len(set(flat))!=len(flat):raise ValueError('Overlapping IDs')
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id')['fold']
    if not (folds.loc[parts[0]]==2).all() or not (folds.loc[parts[1]+parts[2]]==1).all():raise ValueError('Wrong folds')
    ids=pd.read_csv(cache/'train_ids.csv',dtype={'item_id':str}).item_id
    meta=json.loads((cache/'train_complete.json').read_text());raw=np.load(cache/'train.npy',mmap_mode='r')
    positions=pd.Index(ids).get_indexer(flat)
    if not ids.is_unique or (positions<0).any() or meta['rows']!=len(ids) or list(raw.shape)!=meta['shape']:
        raise ValueError('Incomplete or unaligned cache')
    views=np.asarray(raw[positions],dtype=np.float32)
    z,retained=image_features(views,n,args.pca_components)
    frame,_,_=assemble(Path('data/AIC_data'),'train');frame=cleaned_geometry(frame).loc[flat]
    selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns']
    cleaner=FeatureCleaner().fit(frame.iloc[:n][selected]);frame=cleaner.transform(frame)
    geometry=frame.fillna(frame.iloc[:n].median().fillna(0)).to_numpy(np.float32)
    geometry=np.clip(StandardScaler().fit(geometry[:n]).transform(geometry),-10,10)
    x=np.concatenate([z,geometry],1)
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    y=pd.read_csv('data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[flat,TARGET_COLUMNS].to_numpy()
    out.mkdir(parents=True);(out/'manifest.json').write_text(json.dumps(manifest,indent=2));records=[]
    settings={'logistic':[.01,.1,1.],'kernel-ridge':[.1,1.,10.],'catboost':[4,6],'tabicl':[1],'svm':[.1,1.],'chain':[.01,.1,1.]}
    tabicl_checkpoint=None
    if args.model=='tabicl':
        from importlib.metadata import version
        from huggingface_hub import hf_hub_download
        from tabicl import TabICLClassifier
        if version('tabicl')!='0.1.4':raise ValueError('Use pinned TabICL0.1.4 for reviewed v1.1 weights')
        tabicl_checkpoint=hf_hub_download('jingang/TabICL-clf','tabicl-classifier-v1.1-0506.ckpt',
            revision='eaf789a9b25ee8486d6f48997ba076f850bbc30b',local_files_only=True)
    for strength in settings[args.model]:
        p=np.zeros((len(y)-n,y.shape[1]))
        iterations=[]
        for j in range(y.shape[1]) if args.model in ['logistic','tabicl','svm'] else []:
            unique=np.unique(y[:n,j])
            if len(unique)==1:p[:,j]=unique[0];continue
            if args.model=='logistic':
                model=LogisticRegression(C=strength,max_iter=1000,random_state=42).fit(x[:n],y[:n,j])
                iterations.append(int(model.n_iter_.max()))
            elif args.model=='svm':
                model=SVC(C=strength,kernel='rbf',gamma='scale',probability=True,random_state=42,
                    cache_size=512).fit(x[:n],y[:n,j])
            else:
                model=TabICLClassifier(n_estimators=1,norm_methods='none',device='cpu',n_jobs=4,
                    use_amp=False,model_path=tabicl_checkpoint,allow_auto_download=False,
                    checkpoint_version='tabicl-classifier-v1.1-0506.ckpt',random_state=42)
                model.fit(x[:n],y[:n,j])
            p[:,j]=model.predict_proba(x[n:])[:,1]
            if args.model=='tabicl':print('LABEL_COMPLETE',TARGET_COLUMNS[j],time.monotonic()-start,flush=True)
        if args.model=='kernel-ridge':
            model=KernelRidge(alpha=strength,kernel='rbf',gamma=1/x.shape[1]).fit(x[:n],y[:n])
            p=np.clip(model.predict(x[n:]),0,1)
        if args.model=='chain':
            # Frequent defects first; quality last. Never append ground-truth
            # labels to calibration/screen inputs, or teacher-force training.
            order=np.r_[np.argsort(-y[:n,:-1].sum(0),kind='stable'),y.shape[1]-1].tolist()
            if min(np.minimum(y[:n].sum(0),n-y[:n].sum(0)))<3:
                raise ValueError('Chain 3-fold training needs three examples per class')
            model=ClassifierChain(LogisticRegression(C=strength,max_iter=1000,random_state=42),
                order=order,cv=StratifiedKFold(3,shuffle=True,random_state=42),
                chain_method='predict_proba',random_state=42)
            model.fit(x[:n],y[:n]);p=np.asarray(model.predict_proba(x[n:]))
        if args.model=='catboost':
            from catboost import CatBoostClassifier
            model=CatBoostClassifier(loss_function='MultiLogloss',iterations=400,depth=strength,
                learning_rate=.05,l2_leaf_reg=5,random_seed=42,thread_count=4,
                verbose=False,allow_writing_files=False)
            model.fit(x[:n],y[:n]);p=np.asarray(model.predict_proba(x[n:]))
            if p.shape!=y[n:].shape:raise ValueError('Unexpected CatBoost multilabel probability shape')
        a,r,t,_=optimize_quality_blend(y[n:n+c],p[:c])
        metrics=competition_score(y[n+c:],enforce_quality_consistency(p[c:],a,r)>=t)
        parameter={'logistic':'C','kernel-ridge':'ridge_alpha','catboost':'depth','tabicl':'n_estimators','svm':'C','chain':'C'}[args.model]
        record={'model':args.model,parameter:strength,
            'metrics':metrics,'max_iterations':max(iterations) if iterations else None,'seconds':time.monotonic()-start}
        if args.model=='chain':record.update(chain_order=order,chain_cv=3,chain_method='predict_proba')
        records.append(record);print(record,flush=True)
        np.savez_compressed(out/f'{parameter}{strength}.npz',probabilities=p,thresholds=t,alpha=a,rule=r)
        (out/'results.json').write_text(json.dumps({'cache':args.cache,'runs':records,
            'pca_components':args.pca_components,'pca_variance_retained':retained,'tabicl_checkpoint':tabicl_checkpoint,
            'note':'All transforms fit on train only. Thresholds fit on calibration. Reused development screening, not independent validation. Regularization sweep is model selection, not evidence of final score. Kernel ridge predictions clipped to [0,1]; not calibrated probabilities.'},indent=2))
    print('FINISHED',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
