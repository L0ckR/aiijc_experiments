"""CPU-only audit of saved DINO dense-depth probabilities and metadata."""
import argparse,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from src.block_calibration_v2 import apply_block_calibration_v2,fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fast(y,b):
 fs=[]
 for j in range(11):
  t=y[:,j].astype(bool);q=b[:,j].astype(bool);tp=np.count_nonzero(t&q);fp=np.count_nonzero(~t&q);fn=np.count_nonzero(t&~q);fs.append(0. if 2*tp+fp+fn==0 else 2*tp/(2*tp+fp+fn))
 s=y[:,:10].sum(0);return {'quality_f1':fs[-1],'artefacts_f1':float(np.dot(fs[:10],s)/s.sum()),'score':10*(fs[-1]+np.dot(fs[:10],s)/s.sum())}
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);c=json.loads(a.parse_args().config.read_text());root=Path(c['root']);r=json.loads((root/'results.json').read_text());rc=json.loads(Path(c['run_config']).read_text());m=json.loads(Path(c['manifest']).read_text());cal=m['parts']['calibration']['ids'];held=m['parts']['screen']['ids'];ids=cal+held;lf=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');yc=lf.loc[cal,TARGET_COLUMNS].to_numpy('i1');yh=lf.loc[held,TARGET_COLUMNS].to_numpy('i1')
 checks={'status':r['status']=='completed','config_hash':sha(c['run_config'])==r['config_sha256'],'source_hash':sha('scripts/train_dino_dense_depth_screen.py')==rc['input_sha256']['scripts/train_dino_dense_depth_screen.py'],'records4':len(r['records'])==4,'splits':r['split_sizes']==[1553,500,1021]}
 recs=[];by={x['arm']:x for x in r['records']}
 for seed in [42,43]:
  assert by[f'depth4_seed{seed}']['warm_sha256']==by[f'depth12_seed{seed}']['warm_sha256']
 for depth in [4,12]:
  for seed in [42,43]:
   name=f'depth{depth}_seed{seed}';x=by[name];z=np.load(root/(name+'_predictions.npz'),allow_pickle=False);p=z['probability'];b=z['prediction'];rp=z['replay_probability'];recipe=fit_block_calibration_v2(yc,p[:500],p[:500,:10]);rb=apply_block_calibration_v2(p,p[:,:10],recipe);q=enforce_quality_consistency(p[500:],recipe['quality']['alpha'],recipe['quality']['rule']);met=fast(yh,b[500:]);aps=average_precision_score(yh,p[500:],average=None);raps=average_precision_score(yh,q,average=None);fs=f1_score(yh,b[500:],average=None,zero_division=0)
   fi=x['first_update'];expected=set(map(str,range(12-depth,12)));grads=fi['block_gradient_norms'];gradok=set(grads)==expected and all(math.isfinite(v) and v>0 for v in grads.values());updateok=fi['sampled_parameter'].startswith(f'backbone.blocks.{12-depth}.') and math.isfinite(fi['parameter_max_update']) and fi['parameter_max_update']>0
   ck=Path(x['checkpoint']);saved=torch.load(ck,map_location='cpu',weights_only=False)
   prep_equal=json.dumps(saved['preprocessing'],sort_keys=True,default=lambda v:np.asarray(v).tolist())==json.dumps(json.loads((root/'preprocessing.json').read_text()),sort_keys=True)
   recs.append({'arm':name,'ids_exact':z['item_id'].astype(str).tolist()==ids,'raw_gpu_replay_max_abs':float(np.max(np.abs(p-rp))),'raw_gpu_replay_matches_report':float(np.max(np.abs(p-rp)))==x['reload_max_abs'],'binary_gpu_replay_reported_exact':x['reload_binary_exact'] is True,'recipe_exact':recipe==x['calibration'],'binary_exact':np.array_equal(rb,b),'score_max_error':max(abs(met[k]-x['screen']['score'][k]) for k in met),'label_f1_max_error':float(np.max(np.abs(fs-np.asarray(x['screen']['label_f1'])))),'raw_ap_max_error':float(np.max(np.abs(aps-np.asarray(x['screen']['raw_ap'])))),'reconciled_ap_max_error':float(np.max(np.abs(raps-np.asarray(x['screen']['reconciled_ap'])))),'updates_exact':x['updates']=={'successful':585,'skipped':0} and saved['updates']==x['updates'],'first_update_ok':gradok and updateok and saved['first_update']==fi,'checkpoint_hash':sha(ck)==x['checkpoint_sha256'],'checkpoint_metadata':saved['depth']==depth and saved['seed']==seed and saved['epochs']==3 and len(saved['training_ids'])==1553,'preprocessing_checkpoint_equals_report':prep_equal})
 checks['records']=all(all(x[k] for k in ['ids_exact','raw_gpu_replay_matches_report','binary_gpu_replay_reported_exact','recipe_exact','binary_exact','updates_exact','first_update_ok','checkpoint_hash','checkpoint_metadata','preprocessing_checkpoint_equals_report']) and x['raw_gpu_replay_max_abs']<=1e-6 and max(x[k] for k in ['score_max_error','label_f1_max_error','raw_ap_max_error','reconciled_ap_max_error'])<1e-12 for x in recs)
 rng=np.random.default_rng(c['bootstrap_seed']);pairs=[]
 for seed in [42,43]:
  a=np.load(root/f'depth4_seed{seed}_predictions.npz',allow_pickle=False)['prediction'][500:];b=np.load(root/f'depth12_seed{seed}_predictions.npz',allow_pickle=False)['prediction'][500:];ma,mb=fast(yh,a),fast(yh,b);ds=[]
  for _ in range(c['bootstrap_replicates']):
   ix=rng.integers(0,len(yh),len(yh));ds.append(fast(yh[ix],b[ix])['score']-fast(yh[ix],a[ix])['score'])
  pairs.append({'seed':seed,'depth12_minus_depth4':mb['score']-ma['score'],'quality_points':10*(mb['quality_f1']-ma['quality_f1']),'defect_points':10*(mb['artefacts_f1']-ma['artefacts_f1']),'ci95':np.quantile(ds,[.025,.975]).tolist(),'positive_fraction':float(np.mean(np.asarray(ds)>0))})
 out={'status':'pass' if all(checks.values()) else 'fail','checks':checks,'records':recs,'paired_bootstrap':pairs,'preprocessing_sha256':sha(root/'preprocessing.json'),'note':'CPU audit recomputes calibration/binaries/metrics from saved arrays. DINO raw replay was executed and asserted by the GPU producer; this audit verifies its saved evidence and hashes without rerunning DINO.'};o=Path(c['output']);o.mkdir(parents=True,exist_ok=True);(o/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
