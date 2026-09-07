"""Feature ablations, control fold, full OOF, then genuine all-data refit.

Fold 0 is untouched during screening. Full OOF after selection is descriptive,
not nested feature-selection validation. No test labels or train-label repairs.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score,roc_auc_score
from sklearn.model_selection import train_test_split
from scipy.stats import ks_2samp
from scripts.experiment_paths import model_default, model_path
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import competition_score,optimize_quality_blend,enforce_quality_consistency
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner


def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item())+'\n')


def calibrate(y,p):
    a,r,t,m=optimize_quality_blend(y,p)
    return {'quality_alpha':a,'quality_rule':r,'thresholds':t.tolist(),'metrics':m}


def binary(p,c):
    return enforce_quality_consistency(p,c['quality_alpha'],c['quality_rule'])>=np.array(c['thresholds'])


def cross_calibrate(y,p):
    # Deterministic alternating halves; ID order is fixed and label independent.
    halves=np.arange(len(y))%2
    pred=np.zeros_like(y,dtype=bool);scores=[]
    for half in [0,1]:
        fit=halves!=half;val=~fit
        pred[val]=binary(p[val],calibrate(y[fit],p[fit]))
        scores.append(competition_score(y[val],pred[val])['score'])
    return competition_score(y,pred),scores,pred


def audit(x,xt,stat,st,y,folds,out):
    anomalies=[]
    for c in x:
        a=x[c].replace([np.inf,-np.inf],np.nan);b=xt[c].replace([np.inf,-np.inf],np.nan)
        ks=ks_2samp(a.dropna(),b.dropna()) if a.notna().any() and b.notna().any() else None
        anomalies.append({'feature':c,'train_missing':float(a.isna().mean()),
            'test_missing':float(b.isna().mean()),'train_unique':int(a.nunique()),
            'ks_statistic':float(ks.statistic) if ks else None})
    pd.DataFrame(anomalies).sort_values('ks_statistic',ascending=False).to_csv(out/'feature_audit.csv',index=False)
    conflicts=[]
    for key in ['mesh_sha256','image_sha256']:
        tmp=stat[[key]].copy();tmp['fold']=folds;tmp['labels']=[''.join(map(str,row)) for row in y]
        for digest,group in tmp.groupby(key):
            if len(group)>1:
                conflicts.append({'hash_type':key,'sha256':digest,'ids':group.index.tolist(),
                    'folds':group.fold.tolist(),'conflicting_labels':group.labels.nunique()>1})
    overlap={key:len(set(stat[key])&set(st[key])) for key in ['mesh_sha256','image_sha256']}
    # Adversarial validation is diagnostic only: never use test membership as a training feature.
    cleaner=FeatureCleaner().fit(x)
    ax=pd.concat([cleaner.transform(x),cleaner.transform(xt)],ignore_index=True)
    ay=np.r_[np.zeros(len(x)),np.ones(len(xt))]
    tr,va=train_test_split(np.arange(len(ax)),test_size=.3,stratify=ay,random_state=42)
    model=CatBoostClassifier(iterations=200,depth=4,thread_count=4,verbose=False,
                            random_seed=42,allow_writing_files=False)
    model.fit(ax.iloc[tr],ay[tr]);auc=roc_auc_score(ay[va],model.predict_proba(ax.iloc[va])[:,1])
    pd.DataFrame({'feature':cleaner.columns,'importance':model.feature_importances_}).sort_values(
        'importance',ascending=False).to_csv(out/'adversarial_importance.csv',index=False)
    save(out/'data_audit.json',{'train_rows':len(x),'test_rows':len(xt),'raw_features':x.shape[1],
        'quality_inconsistencies':int((y[:,-1]!=(y[:,:-1].sum(1)==0)).sum()),
        'duplicate_groups':conflicts,'train_test_hash_overlap':overlap,'adversarial_auc':auc,
        'cleaning':'Inf -> NaN; train-fitted constant/duplicate columns removed; sampled topology masked. No objects or labels removed.',
        'caveat':'Byte hashes detect exact file copies only, not all geometric duplicates.'})


def model_params(iterations,depth,threads,seed,multi=True):
    return dict(iterations=iterations,depth=depth,learning_rate=.05,
        loss_function='MultiLogloss' if multi else 'Logloss',
        l2_leaf_reg=5,random_strength=.5,bootstrap_type='Bernoulli',subsample=.85,
        random_seed=seed,thread_count=threads,allow_writing_files=False,verbose=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/AIC_data')
    ap.add_argument('--output',default=model_default('models_stat_v1'));ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--screen-iterations',type=int,default=300);ap.add_argument('--final-iterations',type=int,default=800)
    args=ap.parse_args();root=Path(args.data);out=model_path(args.output);out.mkdir(parents=True,exist_ok=True)
    config_path=out/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=vars(args):
        raise ValueError('Output contains a different experiment configuration; use a new --output')
    save(config_path,vars(args))
    x,groups,stat=assemble(root,'train');xt,_,st=assemble(root,'test')
    xt=xt.reindex(columns=x.columns)
    labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id')
    x=x.loc[labels.index];stat=stat.loc[labels.index]
    y=labels[TARGET_COLUMNS].to_numpy(np.int8)
    assignments=pd.read_csv(model_path('models/folds.csv'),dtype={'item_id':str}).set_index('item_id')
    if set(assignments.index)!=set(x.index):raise ValueError('Fold IDs do not match')
    folds=assignments.loc[x.index,'fold'].to_numpy()
    assignments.loc[x.index].to_csv(out/'folds.csv')
    audit(x,xt,stat,st,y,folds,out)
    raw=x.copy();x=cleaned_geometry(x);xt=cleaned_geometry(xt)
    groups['base_clean']=groups['base']+groups['topology']+['clean_original_faces_sampled']
    screen_train=np.flatnonzero(folds==2);screen_val=np.flatnonzero(folds==1)
    results=[]

    def screen(name,columns,frame=x):
        cache=out/f'screen_{name}.npz';start=time.time()
        cleaner=FeatureCleaner().fit(frame.iloc[screen_train][columns])
        if cache.exists():
            with np.load(cache) as data:p=data['p']
        else:
            model=CatBoostClassifier(**model_params(args.screen_iterations,5,args.threads,42))
            model.fit(cleaner.transform(frame.iloc[screen_train]),y[screen_train])
            p=np.asarray(model.predict_proba(cleaner.transform(frame.iloc[screen_val])))
            np.savez_compressed(cache,p=p)
        metrics,halves,pred=cross_calibrate(y[screen_val],p)
        result={'name':name,'features':len(cleaner.columns),'metrics':metrics,'half_scores':halves,
                'seconds':time.time()-start,'columns':columns}
        results.append(result);save(out/'screen_results.json',results)
        print('SCREEN',name,metrics,halves,'seconds',round(time.time()-start,1),flush=True)
        return result,p,pred

    original,_,_=screen('original',groups['base'],raw)
    base,_,_=screen('clean_topology',groups['base_clean'])
    selected=list(groups['base_clean']);current=base
    # Greedy block additions, fixed order specified before results are observed.
    for group in ['tri','local','render','ratio']:
        candidate,_,_=screen('add_'+group,selected+groups[group])
        gain=candidate['metrics']['score']-current['metrics']['score']
        accepted=gain>.03 and all(a>b for a,b in zip(candidate['half_scores'],current['half_scores']))
        candidate.update(delta=gain,accepted=accepted)
        if accepted:selected+=groups[group];current=candidate
        save(out/'screen_results.json',results)
    save(out/'selection.json',{'columns':selected,'screen_score':current['metrics'],
        'protocol':'Train fold 2; score fold 1 with cross-calibrated halves. Fold 0 reserved for confirmation.',
        'rule':'Block added only if delta > 0.03 and positive in both halves. Fixed block order.'})

    # Confirmation uses identical model capacity for baseline and selected features.
    control=[];control_predictions=[]
    for name,columns in [('baseline',groups['base_clean']),('selected',selected)]:
        tr=np.flatnonzero(folds!=0);va=np.flatnonzero(folds==0)
        cleaner=FeatureCleaner().fit(x.iloc[tr][columns])
        model=CatBoostClassifier(**model_params(args.screen_iterations,5,args.threads,42))
        model.fit(cleaner.transform(x.iloc[tr]),y[tr])
        p=np.asarray(model.predict_proba(cleaner.transform(x.iloc[va])))
        # Calibration learned only from fold 1 predictions of a fold-2-trained model.
        sm=CatBoostClassifier(**model_params(args.screen_iterations,5,args.threads,42))
        sc=FeatureCleaner().fit(x.iloc[screen_train][columns])
        sm.fit(sc.transform(x.iloc[screen_train]),y[screen_train])
        cp=np.asarray(sm.predict_proba(sc.transform(x.iloc[screen_val])))
        calibration=calibrate(y[screen_val],cp)
        pred=binary(p,calibration)
        control_predictions.append(pred)
        control.append({'name':name,'metrics':competition_score(y[va],pred)})
        np.savez_compressed(out/f'control_{name}.npz',p=p,pred=pred,y=y[va])
        save(out/'control_results.json',control);print('CONTROL',control[-1],flush=True)

    rng=np.random.default_rng(2026);deltas=[]
    truth=y[folds==0]
    for _ in range(200):
        sample=rng.integers(0,len(truth),len(truth))
        deltas.append(competition_score(truth[sample],control_predictions[1][sample])['score']-
                      competition_score(truth[sample],control_predictions[0][sample])['score'])
    save(out/'control_bootstrap.json',{'paired_resamples':200,'seed':2026,
        'delta':control[1]['metrics']['score']-control[0]['metrics']['score'],
        'percentile_95_interval':np.quantile(deltas,[.025,.975]).tolist(),
        'note':'Object bootstrap conditional on fitted models; does not include training or selection uncertainty.'})

    # Stronger per-label learners; fixed iterations (no stopping on outer validation).
    oof=np.zeros_like(y,dtype=float);importance=[]
    for fold in [0,1,2]:
        tr=np.flatnonzero(folds!=fold);va=np.flatnonzero(folds==fold)
        cleaner=FeatureCleaner().fit(x.iloc[tr][selected])
        fold_dir=out/f'fold_{fold}';fold_dir.mkdir(exist_ok=True)
        save(fold_dir/'features.json',{'columns':cleaner.columns,'dropped':cleaner.dropped})
        for j,target in enumerate(TARGET_COLUMNS):
            path=fold_dir/(target.removeprefix('OUTPUT:')+'.cbm')
            model=CatBoostClassifier(**model_params(args.final_iterations,6,args.threads,42+fold,False),
                                    auto_class_weights='SqrtBalanced')
            if path.exists():model.load_model(path)
            else:
                model.fit(cleaner.transform(x.iloc[tr]),y[tr,j]);model.save_model(path)
            oof[va,j]=model.predict_proba(cleaner.transform(x.iloc[va]))[:,1]
            importance.extend({'fold':fold,'target':target,'feature':c,'importance':float(v)}
                              for c,v in zip(cleaner.columns,model.feature_importances_))
            print('CV',fold,target,flush=True)
    columns=['p_'+c for c in TARGET_COLUMNS]
    pd.DataFrame(oof,index=x.index,columns=columns).rename_axis('item_id').to_csv(out/'oof_geometry.csv')
    pd.DataFrame(importance).to_csv(out/'feature_importance.csv',index=False)
    calibration=calibrate(y,oof)
    pred=np.zeros_like(y,dtype=bool)
    for fold in [0,1,2]:
        tr=folds!=fold;va=~tr
        pred[va]=binary(oof[va],calibrate(y[tr],oof[tr]))
    calibration['cross_calibrated_metrics']=competition_score(y,pred)
    calibration['per_label_f1']=dict(zip(TARGET_COLUMNS,f1_score(y,pred,average=None,zero_division=0).tolist()))
    calibration['caveat']='OOF after feature selection, not nested validation. Control fold confirms screening model only.'
    save(out/'calibration.json',calibration)
    print('OOF',calibration,flush=True)
    # Genuine final refit on all 8964 rows, never feed test labels or features into fit.
    full=out/'full_train';full.mkdir(exist_ok=True)
    cleaner=FeatureCleaner().fit(x[selected]);test_p=np.zeros((len(xt),len(TARGET_COLUMNS)))
    save(full/'features.json',{'columns':cleaner.columns,'dropped':cleaner.dropped})
    for j,target in enumerate(TARGET_COLUMNS):
        path=full/(target.removeprefix('OUTPUT:')+'.cbm')
        model=CatBoostClassifier(**model_params(args.final_iterations,6,args.threads,42,False),
                                auto_class_weights='SqrtBalanced')
        if path.exists():model.load_model(path)
        else:
            model.fit(cleaner.transform(x),y[:,j]);model.save_model(path)
        test_p[:,j]=model.predict_proba(cleaner.transform(xt))[:,1]
        print('FULL',target,flush=True)
    pd.DataFrame(test_p,index=xt.index,columns=columns).rename_axis('item_id').to_csv(full/'probabilities.csv')
    submission=pd.DataFrame(binary(test_p,calibration).astype(np.int8),index=xt.index,columns=SUBMISSION_COLUMNS)
    submission.index.name='item_id';submission.to_csv(full/'submission.csv')
    save(full/'manifest.json',{'training_rows':len(x),'seed':42,'iterations':args.final_iterations,
        'training_id_sha256':hashlib.sha256('\n'.join(x.index).encode()).hexdigest(),
        'submission_sha256':hashlib.sha256((full/'submission.csv').read_bytes()).hexdigest(),
        'calibration_source':str(out/'calibration.json'),'full_refit':True})
    print('DONE',full/'submission.csv',flush=True)


if __name__=='__main__':main()
