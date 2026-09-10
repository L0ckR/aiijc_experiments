"""Fixed weight KD quality intervention with exact Stack7 defects, three nested outers."""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.evaluate_stack7_saved_additions_r01 import sha,read,write,unique,binary,probability,labels,stats
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from threadpoolctl import threadpool_limits

def bootstrap(y,bits,fold):
 names=list(bits);design=np.concatenate([np.stack([(y==1)&(b==1),(y==0)&(b==1),(y==1)&(b==0)],-1).reshape(len(y),33) for b in bits.values()],1).astype(float)
 groups=[np.flatnonzero((fold==o)&(y[:,-1]==q)) for o in range(3) for q in range(2)];rng=np.random.default_rng(20260910);draws=[]
 with threadpool_limits(limits=4):
  for _ in range(20):
   weights=np.zeros((100,len(y)))
   for g in groups:weights[:,g]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=100)
   v=(weights@design).reshape(100,len(names),11,3);tp,fp,fn=v[...,0],v[...,1],v[...,2];den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros_like(tp),where=den!=0);support=(tp+fn)[...,:10];d=(f[...,:10]*support).sum(-1)/support.sum(-1);draws.append(10*(f[...,-1]+d))
 draws=np.concatenate(draws);return {k:np.quantile(draws[:,i]-draws[:,0],[.025,.975]).tolist() for i,k in enumerate(names) if i}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=read(a.config);t=time.monotonic()
 assert c['alpha']==.2 and c['primary']=='mean42_43'
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 out=Path(c['output']);assert not out.exists();s=read(c['splits']);ids=unique(s['item_ids']);idx={x:i for i,x in enumerate(ids)}
 z=np.load(c['stack_predictions'],allow_pickle=False);k=np.load(c['kd_predictions'],allow_pickle=False)
 assert unique(z['item_id'])==unique(k['pooled_item_id'])==ids
 baseline=binary(z['stack7_binary'],8964);raw={};fold=np.full(8964,-1,dtype=np.int8);base_rec={}
 parent=read(c['stack_results']);records=[]
 for o in s['outer_splits']:
  no=o['outer'];dev,cal,held=[unique(o[x]) for x in ['dev_ids','cal_ids','held_ids']];assert not set(dev)&(set(cal)|set(held)) and not set(cal)&set(held)
  assert unique(k[f'o{no}_item_id'])==cal+held;ix=np.array([idx[x] for x in held]);assert np.all(fold[ix]==-1);fold[ix]=no
  sc=probability(z[f'o{no}_stack7_cal_q'],len(cal));sh=probability(z[f'o{no}_stack7_held_q'],len(held));sd=probability(z[f'o{no}_stack7_held_d'],len(held),10)
  old=next(r['recipe'] for r in parent['per_outer'] if r['outer']==no and r['method']=='stack7');base_rec[no]=old
  assert np.array_equal(apply_block_calibration_v2(sh,sd,old),baseline[ix]);assert np.array_equal(sh,z['stack7_probability'][ix])
  values={f'seed{seed}':probability(k[f'o{no}_stack7_kd_seed{seed}_raw'],len(cal)+len(held)) for seed in [42,43]};values['mean42_43']=(values['seed42']+values['seed43'])/2
  for name,v in values.items():
   key=f'o{no}_{name}';raw[key]=.8*np.concatenate([sc,sh])+.2*v;records.append((no,name,key,cal,held,ix))
 assert set(fold)=={0,1,2};out.mkdir(parents=True);np.savez_compressed(out/'raw_before_calibration.npz',**raw)
 write(out/'raw_complete.json',{'sha256':sha(out/'raw_before_calibration.npz'),'config_sha256':sha(a.config),'variants':list(['seed42','seed43','mean42_43'])})
 bits={name:baseline.copy() for name in ['stack7','seed42','seed43','mean42_43']};recipes={}
 for no,name,key,cal,held,ix in records:
  q=raw[key];yc=labels(c['labels'],cal);scd=z[f'o{no}_stack7_cal_d'];shd=z[f'o{no}_stack7_held_d'];recipe=fit_block_calibration_v2(yc,q[:len(cal)],scd);pred=apply_block_calibration_v2(q[len(cal):],shd,recipe);assert np.array_equal(pred[:,:10],baseline[ix,:10]);bits[name][ix]=pred;recipes[key]=recipe
 np.savez_compressed(out/'binaries_before_held.npz',item_id=np.array(ids),outer_fold=fold,**bits);write(out/'recipes.json',recipes)
 write(out/'recipes_complete.json',{'raw_sha256':sha(out/'raw_before_calibration.npz'),'binary_sha256':sha(out/'binaries_before_held.npz'),'recipes_sha256':sha(out/'recipes.json')})
 y=labels(c['labels'],ids);pooled={name:stats(y,b) for name,b in bits.items()};per={str(o):{name:stats(y[fold==o],b[fold==o]) for name,b in bits.items()} for o in range(3)};rest={name:stats(y[fold!=0],b[fold!=0]) for name,b in bits.items()};ci=bootstrap(y,bits,fold)
 assert pooled['stack7']['score']==parent['pooled']['stack7']['metrics']['score']
 delta={name:pooled[name]['score']-pooled['stack7']['score'] for name in ci}
 positive=sum(per[str(o)]['mean42_43']['score']>per[str(o)]['stack7']['score'] for o in range(3))
 criterion={'pooled_primary_positive':delta['mean42_43']>0,'at_least_two_positive_outers':positive>=2,'outer1_2_positive':rest['mean42_43']['score']>rest['stack7']['score'],'both_seed_pooled_nonnegative':delta['seed42']>=0 and delta['seed43']>=0}
 result={'status':'completed','pooled':pooled,'per_outer':per,'outer1_2':rest,'score_delta':delta,'conditional_ci95':ci,'candidate_criterion':criterion,'candidate_criterion_met':all(criterion.values()),'config_sha256':sha(a.config),'source_sha256':sha(__file__),'seconds':time.monotonic()-t,'limitations':['Reused nested development data; outer0 informed this quality-only followup.','Fixed weight .2, no seed or fold selection; mean of raw two seeds is primary.','No additional LB measurement; confidence intervals are uncertainty, not an automatic veto.']};write(out/'results.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
