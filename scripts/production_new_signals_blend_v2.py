"""Evaluate and export fixed/nested PAQA and surface additions to stat10 production."""
from __future__ import annotations
import argparse,hashlib,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from scripts.evaluate_image_candidate import calibration_splits
from scripts.production_text_softblend import bootstrap
from src.block_calibration import fit_block_calibration,apply_block_calibration
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.metrics import competition_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_csv(path,ids):
 d=pd.read_csv(path,dtype={'item_id':str}).set_index('item_id');cols=['p_'+x for x in TARGET_COLUMNS]
 if not d.index.is_unique or not set(ids).issubset(d.index) or not set(cols).issubset(d.columns):raise ValueError('CSV contract '+str(path))
 a=d.loc[ids,cols].to_numpy(np.float64)
 if a.shape!=(len(ids),11) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:raise ValueError('probabilities '+str(path))
 return a
def block_raw(qbase,dbase,qexpert,dexpert,qweight,dweight):
 q=(1-qweight)*qbase+qweight*qexpert;d=(1-dweight)*dbase+dweight*dexpert[:,:10]
 return q,d
def predict_changed(q,d,recipe,reference,change_q,change_d):
 fresh=apply_block_calibration(q,d,recipe);out=reference.copy()
 if change_d:out[:,:10]=fresh[:,:10]
 if change_q:out[:,10]=fresh[:,10]
 return out
def crossfit_arm(y,q,d,reference,splits,change_q,change_d,ids):
 out=reference.copy();records=[]
 for part,(fit,held) in enumerate(splits):
  recipe=fit_block_calibration(y[fit],q[fit],d[fit]);out[held]=predict_changed(q[held],d[held],recipe,reference[held],change_q,change_d)
  records.append({'part':part,'fit_ids':ids[fit].tolist(),'held_ids':ids[held].tolist(),'recipe':recipe})
 return out,records
def make_crossfit_baseline(y,qbase,dbase,splits,ids):
 out=np.zeros((len(y),11),np.int8);records=[]
 for part,(fit,held) in enumerate(splits):
  recipe=fit_block_calibration(y[fit],qbase[fit],dbase[fit]);out[held]=apply_block_calibration(qbase[held],dbase[held],recipe)
  records.append({'part':part,'fit_ids':ids[fit].tolist(),'held_ids':ids[held].tolist(),'recipe':recipe})
 return out,records
def choose_inner(y,qbase,dbase,paqa,surface):
 splits=calibration_splits(y);qw=[0.,.05,.10];dw=[0.,.05,.10];qscore={};dscore={}
 inner_ids=np.arange(len(y)).astype(str);reference,baseline_records=make_crossfit_baseline(y,qbase,dbase,splits,inner_ids)
 for w in qw:
  q,d=block_raw(qbase,dbase,paqa,surface,w,0);b,_=crossfit_arm(y,q,d,reference,splits,w>0,False,np.arange(len(y)).astype(str));qscore[str(w)]=competition_score(y,b)['quality_f1']
 for w in dw:
  q,d=block_raw(qbase,dbase,paqa,surface,0,w);b,_=crossfit_arm(y,q,d,reference,splits,False,w>0,np.arange(len(y)).astype(str));dscore[str(w)]=competition_score(y,b)['artefacts_f1']
 qbest=max(qw,key=lambda w:(qscore[str(w)],-w));dbest=max(dw,key=lambda w:(dscore[str(w)],-w))
 return qbest,dbest,{'quality_f1':qscore,'artefacts_f1':dscore,'tie_break':'lower weight','baseline_records':baseline_records}
def detail(y,raw,b,base):
 support=y[:,:10].sum(0);total=support.sum();out={}
 for j,n in enumerate(TARGET_COLUMNS):
  f=float(f1_score(y[:,j],b[:,j],zero_division=0));bf=float(f1_score(y[:,j],base[:,j],zero_division=0))
  out[n]={'support':int(y[:,j].sum()),'f1':f,'AP':float(average_precision_score(y[:,j],raw[:,j])),'contribution_delta':float(10*(f-bf) if j==10 else 10*support[j]/total*(f-bf))}
 return out
def validate_signal_provenance(metadata,config_path):
 if metadata.get('status')!='completed' or metadata.get('rows')!=8964 or metadata.get('test_rows')!=669 or metadata.get('full_refit') is not True or metadata.get('original_folds')!=[0,1,2]:raise ValueError('signal training provenance metadata')
 source=metadata.get('source_sha256',{})
 if source.get('config')!=sha(config_path) or source.get('src/config.py')!=sha('src/config.py'):raise ValueError('signal config/label-order provenance')
 runs=metadata.get('runs',[]);expected=[('paqa',None),('zero',42),('zero',43),('surface',42),('surface',43)]
 for arm,seed in expected:
  selected=[r for r in runs if r.get('arm')==arm and r.get('seed')==seed]
  oof=[r for r in selected if r.get('fold') in (0,1,2)];full=[r for r in selected if r.get('fold')=='full']
  if sorted(r['fold'] for r in oof)!=[0,1,2] or sum(r.get('prediction_rows',0) for r in oof)!=8964 or len(full)!=1 or full[0].get('training_rows')!=8964 or full[0].get('prediction_rows')!=669:raise ValueError('signal OOF/full coverage '+arm+str(seed))
  for r in selected:
   if len(r.get('checkpoint_sha256',''))!=64 or sha(r['checkpoint'])!=r['checkpoint_sha256']:raise ValueError('signal checkpoint '+str(r.get('checkpoint')))
def path_hashes(paths):
 return {str(p):sha(p) for p in paths}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 for n in ('results.json','submission.csv','candidate_new_blend.csv','best_lb_reference.csv'):
  if (out/n).exists():raise FileExistsError('fresh output required: '+n)
 paths=[a.config,__file__,c['labels'],c['folds'],c['signals'],c['signals_metadata'],c['signals_training_config'],c['production_binary'],c['best_lb_submission'],*c['validation_sources'],*c['test_sources'],'src/block_calibration.py','src/metrics.py','scripts/evaluate_image_candidate.py','scripts/production_text_softblend.py']
 for p,h in c['input_sha256'].items():
  if len(h)!=64 or sha(p)!=h:raise ValueError('hash mismatch '+p)
 lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');folds=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id')
 if not lab.index.is_unique or not folds.index.is_unique or set(lab.index)!=set(folds.index):raise ValueError('label/fold IDs')
 ids=lab.index[folds.loc[lab.index,'fold'].to_numpy()==0];y=lab.loc[ids,TARGET_COLUMNS].to_numpy(np.int8);splits=calibration_splits(y)
 val=[load_csv(p,ids) for p in c['validation_sources']];qbase=.5*val[0]+.5*val[1];dbase=.45*val[0][:,:10]+.45*val[1][:,:10]+.10*val[2][:,:10]
 refz=np.load(c['production_binary'],allow_pickle=False);rp=pd.Index(refz['item_id'].astype(str)).get_indexer(ids)
 if len(refz['item_id'])!=3003 or len(set(refz['item_id'].astype(str)))!=3003 or (rp<0).any():raise ValueError('production IDs')
 reference=np.asarray(refz['prediction'][rp],np.int8)
 sig=np.load(c['signals'],allow_pickle=False);sid=sig['item_id'].astype(str)
 required={'item_id','fold','surface_oof_42','surface_oof_43','zero_oof_42','zero_oof_43','paqa_oof','test_item_id','surface_test_42','surface_test_43','zero_test_42','zero_test_43','paqa_test'}
 if not required.issubset(sig.files) or len(sid)!=8964 or len(set(sid))!=8964:raise ValueError('signal package')
 metadata=json.loads(Path(c['signals_metadata']).read_text());json.loads(Path(c['signals_training_config']).read_text());validate_signal_provenance(metadata,c['signals_training_config'])
 fold_pos=folds.index.get_indexer(sid)
 if (fold_pos<0).any() or not np.array_equal(np.asarray(sig['fold']),folds.iloc[fold_pos]['fold'].to_numpy()):raise ValueError('all-OOF fold lineage')
 sp=pd.Index(sid).get_indexer(ids)
 if (sp<0).any() or not np.all(sig['fold'][sp]==0):raise ValueError('signal fold0 IDs')
 for key in required-{'item_id','fold','test_item_id'}:
  value=np.asarray(sig[key]);expected=(8964,11) if '_oof' in key else (669,11)
  if value.shape!=expected or not np.isfinite(value).all() or value.min()<0 or value.max()>1:raise ValueError('signal array '+key)
 surface=.5*np.asarray(sig['surface_oof_42'][sp],float)+.5*np.asarray(sig['surface_oof_43'][sp],float);paqa=np.asarray(sig['paqa_oof'][sp],float)
 if surface.shape!=qbase.shape or paqa.shape!=qbase.shape or not np.isfinite(surface).all() or not np.isfinite(paqa).all():raise ValueError('signal probabilities')
 # Exact production reconstruction: separate baseline quality and stat10 defect calibration.
 zero,zero_rec=crossfit_arm(y,qbase,dbase,reference,splits,True,True,ids.to_numpy(str))
 if not np.array_equal(zero,reference):raise AssertionError('zero local replay')
 arms={'baseline':(0.,0.,'base',False,False),'surface_def10':(0.,.10,'surface',False,True),'surface_q10':(.10,0.,'surface',True,False),'paqa_q10':(.10,0.,'paqa',True,False),'surface_both10':(.10,.10,'surface',True,True),'surface_def10_paqa_q10':(.10,.10,'mixed',True,True)}
 if 'zero_oof_42' in sig.files and 'zero_oof_43' in sig.files:arms['zerohead_def10']=(0.,.10,'zero',False,True)
 preds={'baseline':reference};raws={};records=[];base_met=competition_score(y,reference)
 for name,(qw,dw,source,cq,cd) in arms.items():
  qe=surface if source=='surface' else paqa;de=surface
  if source=='mixed':qe=paqa
  if source=='zero':de=.5*np.asarray(sig['zero_oof_42'][sp],float)+.5*np.asarray(sig['zero_oof_43'][sp],float)
  q,d=block_raw(qbase,dbase,qe,de,qw,dw);b,recs=crossfit_arm(y,q,d,reference,splits,cq,cd,ids.to_numpy(str));preds[name]=b;raws[name]=np.column_stack([d,q[:,10]])
  met=competition_score(y,b);part=[competition_score(y[h],b[h])['score']-competition_score(y[h],reference[h])['score'] for _,h in splits];ci=bootstrap(y,b,reference,c['bootstrap_seed'],c['bootstrap_draws'])
  records.append({'name':name,'qweight':qw,'dweight':dw,'source':source,'metrics':met,'delta':met['score']-base_met['score'],'partition_deltas':part,'positive_partitions':sum(x>0 for x in part),'conditional_bootstrap95':ci,'eligible':name not in ('baseline','zerohead_def10') and met['score']>base_met['score'] and sum(x>0 for x in part)>=2,'recipes':recs,'quality_exact':bool(np.array_equal(b[:,10],reference[:,10])) if not cq else None,'defects_exact':bool(np.array_equal(b[:,:10],reference[:,:10])) if not cd else None,'per_label':detail(y,np.column_stack([d,q[:,10]]),b,reference)})
 # Nested selection: PAQA quality weight and surface defect weight selected independently inside each outer fit.
 nested=reference.copy();nested_parts=[]
 for part,(outerfit,held) in enumerate(splits):
  qw,dw,inner=choose_inner(y[outerfit],qbase[outerfit],dbase[outerfit],paqa[outerfit],surface[outerfit]);q,d=block_raw(qbase,dbase,paqa,surface,qw,dw);recipe=fit_block_calibration(y[outerfit],q[outerfit],d[outerfit]);nested[held]=predict_changed(q[held],d[held],recipe,reference[held],qw>0,dw>0);nested_parts.append({'part':part,'selected_qweight':qw,'selected_dweight':dw,'inner_crosscal':inner,'outer_fit_ids':ids[outerfit].tolist(),'outer_held_ids':ids[held].tolist(),'refit_recipe':recipe})
 preds['nested']=nested;nm=competition_score(y,nested);npart=[competition_score(y[h],nested[h])['score']-competition_score(y[h],reference[h])['score'] for _,h in splits];nci=bootstrap(y,nested,reference,c['bootstrap_seed'],c['bootstrap_draws']);records.append({'name':'nested','metrics':nm,'delta':nm['score']-base_met['score'],'partition_deltas':npart,'positive_partitions':sum(x>0 for x in npart),'conditional_bootstrap95':nci,'eligible':nm['score']>base_met['score'] and sum(x>0 for x in npart)>=2,'outer_records':nested_parts})
 # Final all-development choice and test export happen only after nested OOF is complete.
 fq,fd,final_inner=choose_inner(y,qbase,dbase,paqa,surface)
 raw_test_ids=np.asarray(sig['test_item_id']).astype(str);best_frame=pd.read_csv(c['best_lb_submission'],dtype={'item_id':str}).set_index('item_id')
 if len(raw_test_ids)!=669 or len(set(raw_test_ids))!=669 or not best_frame.index.is_unique or set(raw_test_ids)!=set(best_frame.index):raise ValueError('test ID contract')
 test_ids=best_frame.index.to_numpy(str);tp=pd.Index(raw_test_ids).get_indexer(test_ids);test=[load_csv(p,test_ids) for p in c['test_sources']];tqbase=.5*test[0]+.5*test[1];tdbase=.45*test[0][:,:10]+.45*test[1][:,:10]+.10*test[2][:,:10]
 tsurface=.5*np.asarray(sig['surface_test_42'][tp],float)+.5*np.asarray(sig['surface_test_43'][tp],float);tpaqa=np.asarray(sig['paqa_test'][tp],float)
 best=best_frame.loc[test_ids,SUBMISSION_COLUMNS].to_numpy(np.int8)
 # Verify zero-test against the immutable best: separate frozen full-data recipes supplied by config.
 production_test_calibration=fit_block_calibration(y,qbase,dbase);zero_test=apply_block_calibration(tqbase,tdbase,production_test_calibration)
 if not np.array_equal(zero_test,best):raise AssertionError('zero test replay')
 def final_for(name):
  if name=='baseline':return best,{'kind':'baseline'}
  if name=='nested':
   qw,dw=fq,fd;qo,do,qt,dt=paqa,surface,tpaqa,tsurface
  else:
   qw,dw,source,_,_=arms[name];qe=tsurface if source=='surface' else tpaqa;de=tsurface
   if source=='mixed':qe=tpaqa
   if source=='zero':de=.5*np.asarray(sig['zero_test_42'][tp],float)+.5*np.asarray(sig['zero_test_43'][tp],float)
   qo=surface if source=='surface' else paqa;do=surface;qt=qe;dt=de
   if source=='mixed':qo=paqa
   if source=='zero':do=.5*np.asarray(sig['zero_oof_42'][sp],float)+.5*np.asarray(sig['zero_oof_43'][sp],float)
  q,d=block_raw(qbase,dbase,qo,do,qw,dw);recipe=fit_block_calibration(y,q,d)
  tq,td=block_raw(tqbase,tdbase,qt,dt,qw,dw);return predict_changed(tq,td,recipe,best,qw>0,dw>0),{'kind':name,'qweight':qw,'dweight':dw,'recipe':recipe}
 eligible=[x for x in records if x['eligible']];chosen=max(eligible,key=lambda x:(x['conditional_bootstrap95'][0],x['delta']))['name'] if eligible else 'baseline'
 nonzero=[x for x in records if x['name'] not in ('baseline','zerohead_def10') and not (x['name']=='nested' and fq==0 and fd==0)];strong=max(nonzero,key=lambda x:x['delta'])['name'];submission,final_recipe=final_for(chosen);candidate,candidate_recipe=final_for(strong)
 def savecsv(path,b):
  f=pd.DataFrame(b,columns=SUBMISSION_COLUMNS);f.insert(0,'item_id',test_ids);f.to_csv(path,index=False)
 if chosen=='baseline':shutil.copyfile(c['best_lb_submission'],out/'submission.csv')
 else:savecsv(out/'submission.csv',submission)
 savecsv(out/'candidate_new_blend.csv',candidate);shutil.copyfile(c['best_lb_submission'],out/'best_lb_reference.csv')
 for p in (out/'submission.csv',out/'candidate_new_blend.csv',out/'best_lb_reference.csv'):
  frame=pd.read_csv(p,dtype={'item_id':str});values=frame[SUBMISSION_COLUMNS].to_numpy()
  if frame.columns.tolist()!=['item_id',*SUBMISSION_COLUMNS] or len(frame)!=669 or frame.item_id.nunique()!=669 or set(frame.item_id)!=set(test_ids) or not np.isin(values,[0,1]).all():raise AssertionError('final CSV contract '+str(p))
 np.savez_compressed(out/'predictions.npz',item_id=ids.to_numpy(str),**preds)
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('input changed during run '+p)
 changes={}
 for name,array in [('submission',submission),('candidate',candidate)]:changes[name]={'by_label':{SUBMISSION_COLUMNS[j]:int(np.count_nonzero(array[:,j]!=best[:,j])) for j in range(11)},'cells':int(np.count_nonzero(array!=best)),'objects':int(np.any(array!=best,axis=1).sum())}
 hashes=path_hashes(paths);result={'status':'completed','baseline_metrics':base_met,'zero_local_exact':True,'zero_test_exact':True,'fixed_and_nested_records':records,'selection_policy':{'eligibility':'pooled delta > 0 and at least 2/3 positive partition deltas; zero-head diagnostic excluded','ranking':'largest lower 95% conditional bootstrap bound, then delta','chosen':chosen,'strongest_nonzero':strong},'final_nested_inner_selection':{'qweight':fq,'dweight':fd,'details':final_inner},'submission_recipe':final_recipe,'candidate_recipe':candidate_recipe,'changed_vs_best':changes,'source_sha256':hashes,'artifacts':{'submission_sha256':sha(out/'submission.csv'),'candidate_sha256':sha(out/'candidate_new_blend.csv'),'best_reference_sha256':sha(out/'best_lb_reference.csv')},'limitations':['Fold0 and source/arm choices are reused development evidence.','Bootstrap is conditional and does not correct prior source discovery.','A new CSV is an exploratory candidate, not an LB improvement claim.']}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
