"""Independent artifact replay for full-triangle candidate versus saved controls."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
from src.block_calibration_v2 import apply_block_calibration_v2,fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def score(y,b):return competition_score(y,b)['score']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);c=json.loads(ap.parse_args().config.read_text());p=Path(c['primary']);r=json.loads((p/'results.json').read_text());z=np.load(p/'predictions.npz',allow_pickle=False);cz=np.load(c['control_predictions'],allow_pickle=False);cr=json.loads(Path(c['control_results']).read_text());m=json.loads(Path(c['manifest']).read_text());parts={k:np.asarray(m['parts'][k]['ids']) for k in ['train','calibration','screen']};lab=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id');yc=lab.loc[parts['calibration'],TARGET_COLUMNS].to_numpy('i1');yh=lab.loc[parts['screen'],TARGET_COLUMNS].to_numpy('i1')
 checks={'pred_hash':sha(p/'predictions.npz')==r['predictions_sha256'],'config_hash':sha(c['run_config'])==r['config_sha256'],'ids':all(np.array_equal(z['cal_ids' if k=='calibration' else k+'_ids'],v) for k,v in parts.items()),'labels':np.array_equal(z['cal_labels'],yc) and np.array_equal(z['screen_labels'],yh),'feature_counts':r['feature_accounting']['full_triangle_nonlocal_count']==127 and r['feature_accounting']['canonical_local_kept_count']==357 and len(r['feature_accounting']['legacy_tri_indicator_kept'])==3 and r['feature_accounting']['other_assembled_inputs_kept_count']==321 and r['feature_accounting']['common_raw_v2_derived_model_columns']==766}
 old={(x['arm'],x['seed']):x for x in cr['records']};new={(x['arm'],x['seed']):x for x in r['candidate_records']};records=[]
 for seed in [42,43]:
  n=f'full_triangle_seed{seed}';x=new[('full_triangle',seed)];pc=z[n+'_p_cal'];ph=z[n+'_p_screen'];recipe=fit_block_calibration_v2(yc,pc,pc[:,:10]);b=apply_block_calibration_v2(ph,ph[:,:10],recipe);q=enforce_quality_consistency(ph,recipe['quality']['alpha'],recipe['quality']['rule'])[:,-1];f=[f1_score(yh[:,j],b[:,j],zero_division=0) for j in range(11)];a=[average_precision_score(yh[:,j],ph[:,j]) for j in range(11)]
  records.append({'seed':seed,'recipe_exact':recipe==x['calibration'],'binary_exact':np.array_equal(b,z[n+'_b_screen']),'score_error':abs(score(yh,b)-x['metrics']['score']),'f1_error':max(abs(f[j]-x['per_label'][TARGET_COLUMNS[j]]['f1']) for j in range(11)),'raw_ap_error':max(abs(a[j]-x['per_label'][TARGET_COLUMNS[j]]['ap_raw']) for j in range(11)),'reconciled_quality_ap_error':abs(average_precision_score(yh[:,-1],q)-x['quality_ap_reconciled']),'model_hash':sha(x['model_path'])==x['model_sha256'],'prep_hash':sha(x['preprocessing_path'])==x['preprocessing_sha256'],'trees':x['tree_count']})
 checks['candidate_replay']=all(x['recipe_exact'] and x['binary_exact'] and x['model_hash'] and x['prep_hash'] and x['trees']==300 and max(x[k] for k in ['score_error','f1_error','raw_ap_error','reconciled_quality_ap_error'])<1e-12 for x in records)
 rng=np.random.default_rng(c['bootstrap_seed']);comparisons=[]
 for seed in [42,43]:
  nb=z[f'full_triangle_seed{seed}_b_screen']
  for arm in ['raw_v2','canonical_v2']:
   cb=cz[f'{arm}_seed{seed}_b_screen'];rr=old[(arm,seed)];assert abs(score(yh,cb)-rr['metrics']['score'])<1e-12
   ds=[]
   for _ in range(c['bootstrap_replicates']):
    ix=rng.integers(0,len(yh),len(yh));ds.append(score(yh[ix],nb[ix])-score(yh[ix],cb[ix]))
   nx=new[('full_triangle',seed)];comparisons.append({'seed':seed,'candidate_minus':arm,'delta':score(yh,nb)-score(yh,cb),'quality_points':10*(nx['metrics']['quality_f1']-rr['metrics']['quality_f1']),'defect_points':10*(nx['metrics']['artefacts_f1']-rr['metrics']['artefacts_f1']),'ci95':np.quantile(ds,[.025,.975]).tolist(),'positive_fraction':float(np.mean(np.asarray(ds)>0))})
 checks['controls_exact']=all(x.get('raw_probability_replay_max_abs')==0 and x.get('binary_exact') and x.get('score_exact') for x in r['saved_control_replay'])
 out={'status':'pass' if all(checks.values()) else 'fail','checks':checks,'records':records,'comparisons':comparisons,'input_sha256':{'primary_results':sha(p/'results.json'),'primary_predictions':sha(p/'predictions.npz'),'control_results':sha(c['control_results']),'control_predictions':sha(c['control_predictions'])}};o=Path(c['output']);o.mkdir(parents=True,exist_ok=True);(o/'results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
