"""Fixed zero-extra-visual token control for completed component-context full r03 inputs."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.metrics import average_precision_score,f1_score
from src.component_context_head import ComponentContextHead
from src.config import TARGET_COLUMNS
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score,enforce_quality_consistency
from scripts.train_component_context_screen import sha,write,load_inputs,relation_tensor
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels,ids_hash
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.tabular_pipeline import assemble,cleaned_geometry

def args(tensors,index):
 return [tensors[key][index] for key in ('organizer','zero','geometry','relation','slot_valid','visual_valid')]
@torch.inference_mode()
def predict(model,tensors,indices):
 model.eval();return np.concatenate([torch.sigmoid(model(*args(tensors,b))).numpy() for b in indices.split(64)])
def evaluate(y,p,b,recipe):
 q=recipe['quality'];recon=enforce_quality_consistency(p,q['alpha'],q['rule'])
 return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,recon,average=None).tolist(),'label_f1':f1_score(y,b,average=None,zero_division=0).tolist()}
def load_orders(path,train_n):
 order=json.loads(Path(path).read_text())
 if len(order)!=40 or any(len(row)!=train_n or sorted(row)!=list(range(train_n)) for row in order):raise ValueError('invalid fixed orders')
 return [np.asarray(row,dtype=np.int64) for row in order]
def run(c,config_path):
 if c['recipe']!={'epochs':40,'batch_size':64,'learning_rate':.0005,'weight_decay':.01,'threads':4,'seeds':[42,43]}:raise ValueError('fixed zero control recipe')
 req={c[k] for k in ['manifest','labels','preprocessing','encoder_config','encoder_runner','existing_results']};req.update(['scripts/train_component_zero_visual_control_r01.py','scripts/train_component_context_screen.py','src/component_context_head.py','src/config.py','src/tabular_pipeline.py','src/block_calibration_v2.py','src/metrics.py','scripts/evaluate_dino_dense_depth_extended.py','scripts/nested_seven_gpu_producer_v2.py',*[str(Path(c['existing_models'])/f'initial_{seed}.pt') for seed in c['recipe']['seeds']],*[str(Path(c['existing_output'])/f'control_{seed}_orders.json') for seed in c['recipe']['seeds']],*[str(Path(c['existing_output'])/f'candidate_{seed}_orders.json') for seed in c['recipe']['seeds']],*[str(Path(c['data_root'])/f'train_{x}.csv') for x in ['features','topology','stat_v1']]])
 if not req.issubset(c['input_sha256']):raise ValueError('missing pins')
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('changed pin: '+p)
 out,models=Path(c['output']),Path(c['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh output/model paths')
 parts=json.loads(Path(c['manifest']).read_text())['parts'];train,cal,screen=[parts[k]['ids'] for k in ('train','calibration','screen')];all_ids=train+cal+screen
 if [len(train),len(cal),len(screen)]!=[1553,500,1021] or len(set(all_ids))!=3074:raise ValueError('manifest')
 scaler=json.loads(Path(c['preprocessing']).read_text())
 if scaler['fit_ids_sha256']!=ids_hash(train):raise ValueError('geometry scaler')
 geometry=transform_geometry(cleaned_geometry(assemble(Path(c['data_root']),'train')[0]),all_ids,scaler)
 tensors,artifacts=load_inputs(c,all_ids,geometry,False);tensors['zero']=torch.zeros_like(tensors['candidate'])
 if not torch.count_nonzero(tensors['zero'])==0:raise AssertionError('zero visual token construction')
 ytrain=read_fit_labels(c['labels'],train);target=torch.from_numpy(ytrain);positive=target.sum(0);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=((len(train)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6))
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);out.mkdir(parents=True);models.mkdir(parents=True);write(out/'input_artifacts.json',artifacts);write(out/'preprocessing.json',scaler)
 recs=[];start=time.monotonic()
 old_records={(r['arm'],r['seed']):r for r in json.loads(Path(c['existing_results']).read_text())['records']}
 for seed in c['recipe']['seeds']:
  old_init=Path(c['existing_models'])/f'initial_{seed}.pt';expected_init=old_records[('control',seed)]['initial_sha256']
  if sha(old_init)!=expected_init:raise ValueError('existing initial SHA')
  control_orders=load_orders(Path(c['existing_output'])/f'control_{seed}_orders.json',len(train));candidate_orders=load_orders(Path(c['existing_output'])/f'candidate_{seed}_orders.json',len(train))
  if any(not np.array_equal(a,b) for a,b in zip(control_orders,candidate_orders)):raise AssertionError('existing matched orders differ')
  initial=torch.load(old_init,map_location='cpu',weights_only=False)
  torch.manual_seed(seed);model=ComponentContextHead();model.load_state_dict(initial,strict=True);torch.manual_seed(seed)
  optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=40);before=next(model.parameters()).detach().clone();losses=[];updates=0
  for epoch,order in enumerate(control_orders,1):
   model.train();total=0.
   for begin in range(0,len(order),64):
    take=torch.from_numpy(order[begin:begin+64]);optimizer.zero_grad(set_to_none=True);loss=criterion(model(*args(tensors,take)),target[take]);
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.); 
    if not torch.isfinite(norm) or norm<=0:raise FloatingPointError('gradient')
    optimizer.step();updates+=1;total+=float(loss.detach())*len(take)
   scheduler.step();losses.append(total/len(train))
  if updates!=1000:raise AssertionError('update count')
  changed=float((next(model.parameters()).detach()-before).abs().max());
  if not np.isfinite(changed) or changed<=0:raise AssertionError('no update')
  ck=models/f'zero_{seed}.pt';torch.save({'model':model.state_dict(),'fit_ids':train,'preprocessing':scaler,'config_sha256':sha(config_path),'initial_sha256':expected_init,'seed':seed,'arm':'zero','updates':updates,'orders_source':str(Path(c['existing_output'])/f'control_{seed}_orders.json')},ck)
  eval_ix=torch.arange(len(train),len(all_ids));p=predict(model,tensors,eval_ix);restored=ComponentContextHead();restored.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True);rp=predict(restored,tensors,eval_ix)
  if not np.array_equal(p,rp):raise AssertionError('raw CPU replay')
  np.savez_compressed(out/f'zero_{seed}_raw.npz',item_id=np.asarray(cal+screen),probability=p,replay_probability=rp)
  # Final raw tensors are persisted before calibration/screen labels are opened.
  yc=read_fit_labels(c['labels'],cal);recipe=fit_block_calibration_v2(yc,p[:500],p[:500,:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);rb=apply_block_calibration_v2(rp,rp[:,:10],recipe);assert np.array_equal(b,rb)
  np.savez_compressed(out/f'zero_{seed}_predictions.npz',item_id=np.asarray(cal+screen),probability=p,prediction=b,replay_probability=rp);write(out/f'zero_{seed}_calibration.json',recipe)
  yh=read_fit_labels(c['labels'],screen);recs.append({'arm':'zero','seed':seed,'initial_sha256':expected_init,'initial_exact_existing_control':True,'orders_exact_existing_control_candidate':True,'updates':updates,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'raw_replay_max_abs':0.,'sampled_parameter_update':changed,'loss_history':losses,'screen':evaluate(yh,p[500:],b[500:],recipe)})
  write(out/'partial_results.json',{'records':recs})
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('changed after run: '+p)
 write(out/'results.json',{'status':'completed','records':recs,'rows':3074,'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'config_sha256':sha(config_path),'input_sha256':c['input_sha256'],'protocol':'Zero extra visual tokens with fixed organizer RGB, geometry, relations and masks. Existing r03 control initial state and forty training orders are loaded and asserted; only two new zero-token fits.','limitations':['Reused development screen. Existing whole/part models are fixed references and were not retrained.']})
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text())
 try:run(c,a.config)
 except BaseException as e:
  Path(c['output']).mkdir(parents=True,exist_ok=True);write(Path(c['output'])/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
