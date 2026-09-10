"""Test direct quality thresholding after a reconciliation-induced loss; fixed .2 KD."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.evaluate_stack7_saved_additions_r01 import sha,read,write,unique,binary,labels,stats
from scripts.evaluate_stack7_kd_quality_nested_r01 import bootstrap
from src.calibration_thresholds import optimize_f1_thresholds
from src.metrics import enforce_quality_consistency

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=read(a.config);t=time.monotonic()
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 assert c['alpha']==.2 and c['primary']=='mean42_43_direct';out=Path(c['output']);assert not out.exists();s=read(c['splits']);ids=s['item_ids'];idx={x:i for i,x in enumerate(ids)};z=np.load(c['stack_predictions'],allow_pickle=False);mixed=np.load(c['frozen_mixtures'],allow_pickle=False);baseline=binary(z['stack7_binary'],8964);assert z['item_id'].astype(str).tolist()==ids;fold=np.full(8964,-1,dtype=np.int8);raw={};records=[]
 parent=read(c['stack_results'])
 for o in s['outer_splits']:
  n=o['outer'];cal=o['cal_ids'];held=o['held_ids'];ix=np.array([idx[x] for x in held]);assert np.all(fold[ix]==-1);fold[ix]=n
  old=next(x['recipe']['quality'] for x in parent['per_outer'] if x['outer']==n and x['method']=='stack7')
  stack=np.concatenate([z[f'o{n}_stack7_cal_q'],z[f'o{n}_stack7_held_q']]);raw[f'o{n}_stack_direct']=stack[:,-1]
  records.append((n,'stack_direct',cal,held,ix))
  for name in ['seed42','seed43','mean42_43']:
   q=mixed[f'o{n}_{name}'];assert q.shape==stack.shape
   for rule in ['direct','baseline_rule']:
    key=name+'_'+rule;raw[f'o{n}_{key}']=q[:,-1] if rule=='direct' else enforce_quality_consistency(q,old['alpha'],old['rule'])[:,-1];records.append((n,key,cal,held,ix))
 assert set(fold)=={0,1,2};out.mkdir(parents=True);np.savez_compressed(out/'quality_scores_before_calibration.npz',**raw);write(out/'raw_complete.json',{'sha256':sha(out/'quality_scores_before_calibration.npz'),'config_sha256':sha(a.config)})
 bits={'stack7':baseline};recipes={}
 for n,key,cal,held,ix in records:
  q=raw[f'o{n}_{key}'];yc=labels(c['labels'],cal)[:,-1:];th=float(optimize_f1_thresholds(yc,q[:len(cal),None])[0]);recipes[f'o{n}_{key}']={'threshold':th,'score_kind':key,'cal_ids':cal}
  if key not in bits:bits[key]=baseline.copy()
  bits[key][ix,-1]=(q[len(cal):]>=th).astype(np.int8)
 np.savez_compressed(out/'binaries_before_held.npz',item_id=np.array(ids),outer_fold=fold,**bits);write(out/'recipes.json',recipes);write(out/'recipes_complete.json',{'binaries_sha256':sha(out/'binaries_before_held.npz'),'recipes_sha256':sha(out/'recipes.json')})
 y=labels(c['labels'],ids);pooled={k:stats(y,b) for k,b in bits.items()};per={str(o):{k:stats(y[fold==o],b[fold==o]) for k,b in bits.items()} for o in range(3)};rest={k:stats(y[fold!=0],b[fold!=0]) for k,b in bits.items()};ci=bootstrap(y,bits,fold);delta={k:pooled[k]['score']-pooled['stack7']['score'] for k in ci}
 for b in bits.values():assert np.array_equal(b[:,:10],baseline[:,:10])
 criterion={'pooled_primary_positive':delta[c['primary']]>0,'at_least_two_positive_outers':sum(per[str(o)][c['primary']]['score']>per[str(o)]['stack7']['score'] for o in range(3))>=2,'outer1_2_positive':rest[c['primary']]['score']>rest['stack7']['score'],'both_seed_direct_pooled_nonnegative':delta['seed42_direct']>=0 and delta['seed43_direct']>=0}
 result={'status':'completed','pooled':pooled,'per_outer':per,'outer1_2':rest,'score_delta':delta,'conditional_ci95':ci,'candidate_criterion':criterion,'candidate_criterion_met':all(criterion.values()),'source_sha256':sha(__file__),'config_sha256':sha(a.config),'seconds':time.monotonic()-t,'limitations':['Follow-up informed by reconciliation failure on reused held fold1; not pristine confirmation.','Primary fixedraw quality mean42/43; same thresholds algorithm allouter.','Baseline-rule controls freeze each original Stack7 quality alpha/rule, then calibrate only threshold; no new rule search.']};write(out/'results.json',result);print(json.dumps({'status':'completed','scores':{k:v['score'] for k,v in pooled.items()},'delta':delta,'criterion':criterion}),flush=True)
if __name__=='__main__':main()
