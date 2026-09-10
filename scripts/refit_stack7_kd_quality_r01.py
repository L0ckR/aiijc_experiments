"""Final original-KD40 seed43 quality candidate; full training and OOF-only calibration."""
from __future__ import annotations
import argparse,copy,json,sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib,numpy as np,pandas as pd,torch
from scripts.train_nested_stack7_distill_r01 import cache_rows,prepare_geometry,fixed_orders,loss_for_arm,predict,read_labels,sha,write_json,teacher_target_at_temperature
from scripts.build_refit_seven_meta import load_source_package,predict_meta
from src.tabular_pipeline import assemble,cleaned_geometry
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.config import TARGET_COLUMNS,SUBMISSION_COLUMNS
from src.nested_seven_contract import SOURCES,ids_sha256

def test_geometry(data_root,ids,scale):
 f,_,_=assemble(Path(data_root),'test');f=cleaned_geometry(f).loc[ids,scale['columns']].replace([np.inf,-np.inf],np.nan).astype(float)
 median=pd.Series(scale['median'],index=scale['columns']);x=f.fillna(median).astype(np.float32).to_numpy();x=np.clip((x-scale['mean'])/scale['std'],-10.,10.)
 if not np.isfinite(x).all():raise ValueError('test geometry nonfinite')
 return x.astype(np.float32)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());h=sha(a.config);started=time.monotonic()
 if c['seed']!=43 or c['epochs']!=40 or c['alpha']!=.2:raise ValueError('fixed posthoc candidate recipe')
 for p,v in c['input_sha256'].items():
  if sha(p)!=v:raise ValueError('changed pin '+p)
 out,models=Path(c['output']),Path(c['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh run paths')
 ids=pd.read_csv(c['labels'],usecols=['item_id'],dtype=str).item_id.tolist();template=pd.read_csv(c['baseline_csv'],dtype={'item_id':str});testids=template.item_id.tolist()
 if len(ids)!=8964 or len(set(ids))!=8964 or len(testids)!=669 or len(set(testids))!=669 or set(ids)&set(testids):raise ValueError('IDs')
 if template.columns.tolist()!=['item_id',*SUBMISSION_COLUMNS] or not np.isin(template[SUBMISSION_COLUMNS].to_numpy(),[0,1]).all():raise ValueError('baseline CSV schema')
 baseline=template[SUBMISSION_COLUMNS].to_numpy(np.int8)
 meta=joblib.load(c['meta']);sources=load_source_package(c['base_oof'],'item_id',list(SOURCES),ids)
 if meta['training_ids']!=ids or meta['sources']!=list(SOURCES):raise ValueError('full meta lineage')
 teacher=predict_meta(meta['models'],sources);target=teacher_target_at_temperature(teacher,2.)
 # Teacher uses in-sample final meta over base OOF, only for training, matching parent role.
 out.mkdir(parents=True);models.mkdir(parents=True)
 np.savez_compressed(out/'training_teacher.npz',item_id=np.array(ids),teacher_probability=teacher,teacher_target_t2=target)
 write_json(out/'teacher_manifest.json',{'role':'training only; meta in-sample on all8964, base producers own OOF; never used to calibrate','rows':8964,'teacher_sha256':sha(out/'training_teacher.npz'),'base_oof_sha256':sha(c['base_oof']),'meta_sha256':sha(c['meta']),'config_sha256':h})
 # Production calibration extends the existing cross-fitted meta calibration with KD own-held raw.
 with np.load(c['meta_crossfit'],allow_pickle=False) as z:
  if z['item_id'].astype(str).tolist()!=ids:raise ValueError('crossfit IDs')
  stack_cal=np.asarray(z['crossfit_raw'],np.float64)
 with np.load(c['kd_oof'],allow_pickle=False) as z:
  if z['pooled_item_id'].astype(str).tolist()!=ids:raise ValueError('KD OOF IDs')
  student_cal=np.asarray(z['pooled_oof_stack7_kd_seed43_raw'],np.float64)
 y=read_labels(c['labels'],ids)
 if fit_block_calibration_v2(y,stack_cal,stack_cal[:,:10])!=meta['calibration']:raise ValueError('original deployment calibration replay')
 mixed_cal=.8*stack_cal+.2*student_cal;recipe=fit_block_calibration_v2(y,mixed_cal,stack_cal[:,:10])
 write_json(out/'quality_recipe.json',{'calibration':recipe,'role':'deployment calibration, not a validation score','stack_source':c['meta_crossfit'],'student_source':c['kd_oof'],'alpha':.2,'seed':43})
 np.savez_compressed(out/'deployment_calibration_inputs.npz',item_id=np.array(ids),stack_crossfit=stack_cal,student_oof=student_cal,mixed_quality_side=mixed_cal)
 # All final training rows are authorized; target labels never come from test.
 views=cache_rows(c['train_cache'],c['train_ids'],ids);testviews=cache_rows(c['test_cache'],c['test_ids'],testids);g,scale=prepare_geometry(c['data_root'],ids,[]);gt=test_geometry(c['data_root'],testids,scale)
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 torch.manual_seed(43);np.random.seed(43);model=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);initial=copy.deepcopy(model.state_dict());torch.save(initial,models/'initial_seed43.pt');orders=fixed_orders(43,len(ids),40)
 np.savez_compressed(out/'orders_seed43.npz',**{f'epoch{i+1}':x for i,x in enumerate(orders)})
 optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40)
 pos=torch.from_numpy(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32));bce=torch.nn.BCEWithLogitsLoss(pos_weight=pos);losses=[];lrs=[];updates=0
 for epoch,order in enumerate(orders,1):
  model.train();epoch_losses=[];lrs.append(float(optimizer.param_groups[0]['lr']))
  for start in range(0,len(order),64):
   take=order[start:start+64];logits=model(torch.from_numpy(views[take]),torch.from_numpy(g[take]));loss=loss_for_arm(logits,torch.from_numpy(y[take]).float(),torch.from_numpy(target[take]),bce,'stack7_kd',2.)
   if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
   optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();updates+=1;epoch_losses.append(float(loss.detach()))
  scheduler.step();losses.append(float(np.mean(epoch_losses)))
  if epoch%5==0:
   progress={'status':'running','pid':os.getpid(),'seed':43,'epoch':epoch,'epochs':40,'updates':updates,'loss':losses[-1],'seconds':time.monotonic()-started};write_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
 assert updates==5640
 ck=models/'kd40_full_seed43.pt';payload={'model':model.state_dict(),'seed':43,'epochs':40,'updates':updates,'training_ids':ids,'test_ids':testids,'training_ids_sha256':ids_sha256(ids),'geometry_preprocessing':scale,'teacher_inputs_sha256':sha(out/'training_teacher.npz'),'teacher_meta_in_sample_on_training':True,'initial_sha256':sha(models/'initial_seed43.pt'),'orders_sha256':sha(out/'orders_seed43.npz'),'config_sha256':h};torch.save(payload,ck)
 student=predict(model,testviews,gt,64);reloaded=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);reloaded.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True);replay=predict(reloaded,testviews,gt,64)
 if not np.array_equal(student,replay):raise ValueError('checkpoint replay failed')
 with np.load(c['stack_test'],allow_pickle=False) as z:
  if z['test_item_id'].astype(str).tolist()!=testids or not np.array_equal(z['test_binary'],baseline):raise ValueError('test baseline alignment')
  stack=np.asarray(z['test_raw'],np.float64)
 mixed=.8*stack+.2*student;newq=apply_block_calibration_v2(mixed,stack[:,:10],recipe)[:,-1];final=baseline.copy();final[:,-1]=newq
 if not np.array_equal(final[:,:10],baseline[:,:10]):raise ValueError('defects changed')
 frame=pd.DataFrame(final,columns=SUBMISSION_COLUMNS);frame.insert(0,'item_id',testids);csv_path=out/'submission.csv';frame.to_csv(csv_path,index=False)
 saved=pd.read_csv(csv_path,dtype={'item_id':str});assert saved.item_id.tolist()==testids and np.array_equal(saved[SUBMISSION_COLUMNS].to_numpy(),final)
 np.savez_compressed(out/'test_outputs.npz',item_id=np.array(testids),stack7_raw=stack,student_raw=student,student_replay_raw=replay,mixed_quality_side=mixed,baseline_binary=baseline,final_binary=final)
 result={'status':'completed','seed':43,'training_rows':8964,'test_rows':669,'updates':updates,'epochs':40,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'initial_sha256':sha(models/'initial_seed43.pt'),'loss_history':losses,'learning_rates':lrs,'quality_changed_cells':int(np.count_nonzero(final[:,-1]!=baseline[:,-1])),'defect_changed_cells':0,'good_old':int(baseline[:,-1].sum()),'good_new':int(final[:,-1].sum()),'quality_low_to_good':int(((baseline[:,-1]==0)&(final[:,-1]==1)).sum()),'quality_good_to_low':int(((baseline[:,-1]==1)&(final[:,-1]==0)).sum()),'submission':str(csv_path),'submission_sha256':sha(csv_path),'test_outputs_sha256':sha(out/'test_outputs.npz'),'config_sha256':h,'source_sha256':sha(__file__),'teacher_sha256':sha(out/'training_teacher.npz'),'recipe_sha256':sha(out/'quality_recipe.json'),'cpu_replay_max_abs':0.,'seconds':time.monotonic()-started,'limitations':['Seed43 selected after nested development results; not independent confirmation.','Final teacher meta in-sample on training is used only as KD training target.','Deployment quality calibration uses meta-crossfit plus student own-held OOF; not a new local score.','LB unknown for this new submission.']};write_json(out/'results.json',result);write_json(out/'progress.json',{'status':'completed','seconds':result['seconds']});print(json.dumps(result),flush=True)
if __name__=='__main__':main()
