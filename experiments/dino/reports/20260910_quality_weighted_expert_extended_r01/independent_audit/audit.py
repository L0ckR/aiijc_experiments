import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,f1_score
ROOT=Path(__file__).resolve().parents[5]
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stats(y,p,b):
 return {'ap':float(average_precision_score(y,p)),'f1':float(f1_score(y,b,zero_division=0)),'tp':int(((y==1)&(b==1)).sum()),'fp':int(((y==0)&(b==1)).sum()),'fn':int(((y==1)&(b==0)).sum()),'tn':int(((y==0)&(b==0)).sum())}
def boot(y,a,b,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):
  ix=rng.integers(0,len(y),len(y));d.append(10*(f1_score(y[ix],b[ix],zero_division=0)-f1_score(y[ix],a[ix],zero_division=0)))
 return {'replicates':n,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_on_fixed_predictions':True}
def main(path):
 s=json.loads(path.read_text());cfgp=ROOT/s['run_config'];cfg=json.loads(cfgp.read_text());out=ROOT/cfg['output'];rawp=out/'raw_predictions_before_extended_labels.npz';resultp=out/'results.json'
 assert sha(cfgp)==s['run_config_sha256'] and sha(ROOT/'scripts/evaluate_quality_weighted_expert_extended_r02.py')==s['runner_sha256'] and sha(resultp)==s['results_sha256'] and sha(rawp)==s['raw_sha256']
 for p,h in cfg['input_sha256'].items():assert sha(ROOT/p)==h,p
 primary=json.loads(resultp.read_text());assert primary['status']=='completed' and primary['rows']==5890 and len(primary['records'])==6
 with np.load(rawp,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 ids=d['item_id'].astype(str);assert len(ids)==len(set(ids))==5890
 known=json.loads((ROOT/cfg['manifest']).read_text())['parts'];known_ids=sum((known[k]['ids'] for k in ('train','calibration','screen')),[]);assert not set(ids)&set(known_ids)
 labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,'OUTPUT:quality'].to_numpy(dtype=np.uint8);assert int(y.sum())==901
 rec={(r['seed'],r['arm']):r for r in primary['records']};rows=[];contrasts={}
 for seed in cfg['seeds']:
  with np.load(ROOT/cfg[f'depth4_seed{seed}'],allow_pickle=False) as z:source_ids=z['item_id'].astype(str);source_b=z['prediction'].astype(np.uint8)
  assert np.array_equal(ids,source_ids);baseline=source_b[:,-1]
  uniform=d[f'uniform_seed{seed}_b'];contrasts[str(seed)]={'uniform_minus_depth4':{'score_delta':10*(f1_score(y,uniform)-f1_score(y,baseline)),'bootstrap':boot(y,baseline,uniform,s['bootstrap_replicates'],s['bootstrap_seed']+seed)}}
  for ai,arm in enumerate(cfg['arms']):
   p=d[f'{arm}_seed{seed}_p'];b=d[f'{arm}_seed{seed}_b'];splice=d[f'{arm}_seed{seed}_spliced_b'];r=rec[(seed,arm)]
   assert np.array_equal(splice[:,:10],source_b[:,:10]) and np.array_equal(splice[:,-1],b)
   m=stats(y,p,b);assert m['ap']==r['quality']['ap_raw'] and m['f1']==r['quality']['f1']
   for k in ('tp','fp','fn'):assert m[k]==r['quality'][k]
   rows.append({'seed':seed,'arm':arm,'quality':m,'defects10_exact':True})
   if arm!='uniform':contrasts[str(seed)][arm+'_minus_uniform']={'score_delta':10*(m['f1']-rec[(seed,'uniform')]['quality']['f1']),'bootstrap':boot(y,uniform,b,s['bootstrap_replicates'],s['bootstrap_seed']+seed+100*(ai+1))}
 result={'status':'passed','rows':5890,'quality_positive':901,'quality_negative':4989,'all_six_metrics_exact':True,'all_six_defect10_exact':True,'records':rows,'contrasts':contrasts,'limitations':'Fixed saved endpoints on reused 5890 labels; conditional bootstrap, no fitting, recalibration, selection, or LB comparison.'}
 (path.parent/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();main(a.config)
