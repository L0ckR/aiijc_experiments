"""Post-LB frozen counterfactuals, with no hidden labels or new output CSV."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.metrics import enforce_quality_consistency

P=Path(__file__).resolve().parent

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def adjusted(raw,recipe):
 q=recipe['quality'];return enforce_quality_consistency(raw,q['alpha'],q['rule'])[:,-1]
def compare(bits,base):return {'good':int(bits.sum()),'changed':int(np.count_nonzero(bits!=base)),'low_to_good':int(((base==0)&bits).sum()),'good_to_low':int(((base==1)&(~bits)).sum())}
def main():
 cfg=read(P/'config.json')
 for p,h in cfg['inputs'].items():assert sha(ROOT/p)==h,p
 out=P/'results.json';assert not out.exists();run=P.parent
 old=read(ROOT/'experiments/ensembles/reports/20260909_stack7_full_refit_r01/export_metadata.json')['calibration'];new=read(run/'output/quality_recipe.json')['calibration']
 summaries={};changed_rows=[]
 for split,file,oldkey,newkey in [('calibration','deployment_calibration_inputs.npz','stack_crossfit','mixed_quality_side'),('test','test_outputs.npz','stack7_raw','mixed_quality_side')]:
  z=np.load(run/'output'/file,allow_pickle=False);raws={'old_raw':z[oldkey],'mixed_raw':z[newkey]};ids=z['item_id'].astype(str);scores={};bits={}
  for rn,raw in raws.items():
   for cn,recipe in [('old_recipe',old),('new_recipe',new)]:
    key=rn+'__'+cn;scores[key]=adjusted(raw,recipe);bits[key]=scores[key]>=recipe['quality']['threshold']
  base=bits['old_raw__old_recipe'];actual=bits['mixed_raw__new_recipe'];summaries[split]={k:compare(v,base) for k,v in bits.items()}
  summaries[split]['score_quantiles']={k:np.quantile(v,[.1,.25,.5,.75,.9]).tolist() for k,v in scores.items()}
  if split=='test':
   assert np.array_equal(base.astype(np.int8),z['baseline_binary'][:,-1]);assert np.array_equal(actual.astype(np.int8),z['final_binary'][:,-1])
   for i in np.flatnonzero(base!=actual):
    row={'item_id':ids[i],'old_quality':int(base[i]),'new_quality':int(actual[i]),'old_raw_quality':float(raws['old_raw'][i,-1]),'mixed_raw_quality':float(raws['mixed_raw'][i,-1])}
    for key,score in scores.items():
     recipe=old if key.endswith('old_recipe') else new
     row[key+'_score']=float(score[i]);row[key+'_margin']=float(score[i]-recipe['quality']['threshold']);row[key+'_bit']=int(bits[key][i])
    changed_rows.append(row)
 pd.DataFrame(changed_rows).to_csv(P/'six_changed_objects.csv',index=False)
 lb=read(run/'leaderboard_result.json');delta=float(lb['delta_from_reported_values']);tol=.000005;solutions=[]
 for total_good in range(670):
  for tp in range(max(0,total_good-533),min(total_good,136)+1):
   for added_tp in range(7):
    if not (0<=total_good-tp-added_tp<=527):continue
    value=10*(2*(tp+added_tp)/(total_good+142)-2*tp/(total_good+136))
    if abs(value-delta)<=tol:solutions.append({'total_good':total_good,'old_tp':tp,'true_good_among_six':added_tp,'implied_score_delta':value})
 result={'status':'completed','inputs':cfg['inputs'],'source_sha256':sha(__file__),'config_sha256':sha(P/'config.json'),'old_quality_recipe':old['quality'],'new_quality_recipe':new['quality'],'four_corners':summaries,'quality_delta_from_reported_scores':delta/10,'conditional_all669_integer_check':{'assumptions':['LB evaluates all669 rows, not an unknown public subset','same evaluation labels and metric; quality weight10 positive class F1','old reported LB14.59367 is rounded to nearest .00001'],'solution_count':len(solutions),'possible_true_good_counts_among_six':sorted(set(x['true_good_among_six'] for x in solutions)),'solutions':solutions,'individual_hidden_labels_identified':False,'coverage_is_known':False},'limitations':['These are label-free recipe application diagnostics, not alternative LB results or a new submission.','Four-corner flips identify sensitivity to frozen probabilities/recipe, not a causal decomposition of hidden score loss.','Integer inference is conditional on all669 coverage, which is not established.','No per-ID test label or pseudo-label is produced.']};out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'completed','four_corner_counts':{s:{k:v for k,v in x.items() if k!='score_quantiles'} for s,x in summaries.items()},'integer_solution_count':len(solutions),'conditional_x':result['conditional_all669_integer_check']['possible_true_good_counts_among_six']}))
if __name__=='__main__':main()
