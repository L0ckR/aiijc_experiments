"""Independent saved-array audit for fixed Stack7 additions; no model inference."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.block_calibration_v2 import apply_block_calibration_v2,fit_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text())
def ids(x):
 v=list(map(str,x));assert v and len(v)==len(set(v));return v
def labels(path,wanted):
 keep=set(wanted)
 with Path(path).open(newline='') as f:r={x['item_id']:[int(x[c]) for c in TARGET_COLUMNS] for x in csv.DictReader(f) if x['item_id'] in keep}
 assert set(r)==keep;z=np.asarray([r[x] for x in wanted]);assert z.shape==(len(wanted),11) and np.isin(z,(0,1)).all();return z.astype(np.int8)
def prob(z,n,w=11):
 x=np.asarray(z);assert x.shape==(n,w) and x.dtype.kind=='f' and np.isfinite(x).all() and (x>=0).all() and (x<=1).all();return x.astype(np.float64,copy=False)
def align(path,key,wanted,expected):
 with np.load(path,allow_pickle=False) as z:source_ids=ids(z['item_id'].astype(str));x=prob(z[key],len(source_ids))
 assert source_ids==expected;loc={x:i for i,x in enumerate(source_ids)};return x[[loc[x] for x in wanted]]
def score(y,b):
 assert y.shape==b.shape and b.dtype==np.int8 and np.isin(b,(0,1)).all();yb=y.astype(bool);bb=b.astype(bool);tp=(yb&bb).sum(0);fp=((~yb)&bb).sum(0);fn=(yb&(~bb)).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11),where=den>0);sup=yb[:,:10].sum(0);a=float(f[:10]@sup/sup.sum());q=float(f[10]);return {'quality_f1':q,'artefacts_f1':a,'score':10*(q+a),'tp':tp.astype(int).tolist(),'fp':fp.astype(int).tolist(),'fn':fn.astype(int).tolist(),'quality_points':10*q,'defect_points':10*a}
def close(a,b):
 if isinstance(a,dict):assert set(a)==set(b);return all(close(a[k],b[k]) for k in a)
 if isinstance(a,list):assert len(a)==len(b);return all(close(x,y) for x,y in zip(a,b))
 if isinstance(a,(float,np.floating)):assert abs(float(a)-float(b))<=1e-12;return True
 assert a==b;return True
def boot(y,bits,comparisons):
 names=list(bits);blocks=[]
 for name in names:
  b=bits[name];blocks.append(np.stack(((y==1)&(b==1),(y==0)&(b==1),(y==1)&(b==0)),-1).reshape(len(y),33))
 design=np.concatenate(blocks,1).astype(np.float64);groups=[np.flatnonzero(y[:,-1]==q) for q in (0,1)];rng=np.random.default_rng(20260910);draw=[]
 with threadpool_limits(limits=4):
  for _ in range(20):
   weights=np.zeros((100,len(y)))
   for group in groups:weights[:,group]=rng.multinomial(len(group),np.full(len(group),1/len(group)),size=100)
   counts=(weights@design).reshape(100,len(names),11,3);tp,fp,fn=counts[...,0],counts[...,1],counts[...,2];den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros_like(tp),where=den!=0);support=(tp+fn)[...,:10];d=(f[...,:10]*support).sum(-1)/support.sum(-1);draw.append(np.stack((10*(f[...,-1]+d),10*f[...,-1],10*d),-1))
 draw=np.concatenate(draw)
 out=[]
 for c in comparisons:
  delta=draw[:,names.index(c['name'])]-draw[:,names.index(c['baseline'])];out.append(dict(zip(('score','quality_points','defect_points'),np.quantile(delta,[.025,.975],axis=0).T.tolist())))
 return out
def main(config):
 c=js(config);out=Path(c['output']);dest=Path(__file__).with_name('saved_additions_results.json')
 if dest.exists():raise FileExistsError('immutable audit output')
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 required=('raw_mixes_before_calibration.npz','raw_complete_before_calibration.json','binaries_before_held.npz','recipes.json','recipes_complete_before_held.json','results.json');assert all((out/x).is_file() for x in required);res=js(out/'results.json');assert res['status']=='completed' and res['config_sha256']==sha(config) and res['runner_sha256']==sha('scripts/evaluate_stack7_saved_additions_r01.py')
 split=js(c['splits']);outer=split['outer_splits'][0];dev,cal,held=[ids(outer[k]) for k in ('dev_ids','cal_ids','held_ids')];assert [len(dev),len(cal),len(held)]==[3976,1985,3003]
 dc=ids(js(c['dino_manifest'])['parts']['calibration']['ids']);fold0=[]
 with Path(c['dino_folds']).open(newline='') as f:fold0=[r['item_id'] for r in csv.DictReader(f) if int(r['fold'])==0]
 assert set(fold0)==set(held) and len(dc)==500 and not set(dc)&set(held);common=[x for x in cal if x in set(dc)];assert len(common)==157;ci=np.asarray([cal.index(x) for x in common],np.int64)
 with np.load(c['stack_predictions'],allow_pickle=False) as z:
  allids=ids(z['item_id'].astype(str));loc={x:i for i,x in enumerate(allids)};base= np.asarray(z['stack7_binary'])[np.asarray([loc[x] for x in held])].astype(np.int8);sqc=prob(z['o0_stack7_cal_q'],len(cal));sqh=prob(z['o0_stack7_held_q'],len(held));sdc=prob(z['o0_stack7_cal_d'],len(cal),10);sdh=prob(z['o0_stack7_held_d'],len(held),10)
 old=next(x for x in js(c['stack_results'])['per_outer'] if x['outer']==0 and x['method']=='stack7');assert np.array_equal(apply_block_calibration_v2(sqh,sdh,old['recipe']),base)
 expected_raw={};branches=[]
 for b in c['branches']:
  kd=b['kind']=='kd';calids=cal if kd else common;expected=cal+held if kd else dc+held;source=align(b['path'],b['raw_key'],calids+held,expected)
  if kd and 'unadapted' in b['name']:
   with np.load(c['kd_parent_predictions'],allow_pickle=False) as z:assert z['o0_item_id'].astype(str).tolist()==expected and np.array_equal(source,z[f'o0_stack7_kd_seed{b["seed"]}_raw'])
  q=np.concatenate((sqc if kd else sqc[ci],sqh));d=np.concatenate((sdc if kd else sdc[ci],sdh));expected_raw[b['name']+'_q']=.8*q+.2*source;expected_raw[b['name']+'_d']=.8*d+.2*source[:,:10];branches.append((b,calids))
 assert len(branches)==10 and len({b['name'] for b,_ in branches})==10
 rawp=out/'raw_mixes_before_calibration.npz';binp=out/'binaries_before_held.npz';recp=out/'recipes.json';rawgate=js(out/'raw_complete_before_calibration.json');bingate=js(out/'recipes_complete_before_held.json');frozen={p:sha(p) for p in (rawp,binp,recp,out/'results.json')}
 assert rawgate=={'raw_sha256':sha(rawp),'config_sha256':sha(config),'common_cal':157,'source_arms':10} and bingate=={'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'recipes_sha256':sha(recp)} and res['gates']==bingate
 recipes=js(recp);expected_bits={'stack7_original':base};yc=labels(c['labels'],cal);assert fit_block_calibration_v2(yc,sqc,sdc)==old['recipe'];t=optimize_f1_thresholds(yc[ci,:10],sdc[ci]);expected_bits['stack7_cal157']=np.column_stack((sdh>=t,base[:,-1])).astype(np.int8);assert recipes['stack7_cal157']=={'defect_thresholds':t.tolist(),'quality':'exact original Stack7 final bit','cal_ids':common}
 with np.load(rawp,allow_pickle=False) as rz:
  assert rz['cal_item_id'].astype(str).tolist()==cal and rz['common_cal_item_id'].astype(str).tolist()==common and rz['held_item_id'].astype(str).tolist()==held and set(rz.files)==set(expected_raw)|{'cal_item_id','common_cal_item_id','held_item_id'}
  for k,v in expected_raw.items():assert rz[k].dtype==np.float64 and np.array_equal(rz[k],v)
  for b,calids in branches:
   key=b['name'];n=len(calids);q,d=expected_raw[key+'_q'],expected_raw[key+'_d']
   if b['kind']=='kd':
    recipe=fit_block_calibration_v2(yc,q[:n],d[:n]);assert recipes[key]=={'recipe':recipe,'cal_ids':calids};bits=apply_block_calibration_v2(q[n:],d[n:],recipe);expected_bits[key+'_full11']=bits.copy()
   else:
    tt=optimize_f1_thresholds(yc[ci,:10],d[:n]);assert recipes[key]=={'defect_thresholds':tt.tolist(),'quality':'exact original Stack7 final bit','cal_ids':calids};bits=np.column_stack((d[n:]>=tt,base[:,-1])).astype(np.int8)
   bits[:,-1]=base[:,-1];expected_bits[key+'_defects_only']=bits
 with np.load(binp,allow_pickle=False) as bz:
  assert bz['held_item_id'].astype(str).tolist()==held and set(bz.files)==set(expected_bits)|{'held_item_id'}
  for k,v in expected_bits.items():assert bz[k].dtype==np.int8 and np.isin(bz[k],(0,1)).all() and np.array_equal(bz[k],v)
 # Held labels enter only after every raw, recipe, and binary is reconstructed.
 y=labels(c['labels'],held);scores={k:score(y,v) for k,v in expected_bits.items()};assert abs(scores['stack7_original']['score']-13.979424486548462)<=1e-12
 for k,v in scores.items():assert close(v,res['results'][k])
 comparisons=[]
 def add(name,baseline):
  comparisons.append({'name':name,'baseline':baseline,**{k+'_delta':scores[name][k]-scores[baseline][k] for k in ('score','quality_points','defect_points')}})
 for k in expected_bits:
  if k!='stack7_original':add(k,'stack7_original')
  if k.startswith('dino_'):add(k,'stack7_cal157')
 for seed in (42,43):
  for suffix in ('full11','defects_only'):add(f'kd_adapted_seed{seed}_{suffix}',f'kd_unadapted_seed{seed}_{suffix}')
  for arm in ('depth12_3ep','depth4_6ep'):add(f'dino_{arm}_seed{seed}_defects_only',f'dino_depth4_3ep_seed{seed}_defects_only')
 assert len(comparisons)==len(res['comparisons']);cis=boot(y,expected_bits,comparisons)
 for i,q in enumerate(comparisons):q['conditional_ci95']=cis[i];assert close(q,res['comparisons'][i])
 assert res['bootstrap']=={'reps':2000,'seed':20260910,'strata':'held quality class','shared_paired_draws':True} and all(sha(p)==h for p,h in frozen.items()) and sha(config)==res['config_sha256']
 dest.write_text(json.dumps({'status':'passed','audit_source_sha256':sha(__file__),'audit_config_sha256':sha(config),'producer_source_sha256':sha('scripts/evaluate_stack7_saved_additions_r01.py'),'producer_results_sha256':sha(out/'results.json'),'all_ten_raw_mixes_exact':True,'all_saved_binaries_exact':True,'baseline_score':scores['stack7_original']['score'],'comparisons':comparisons,'limitations':res['limitations']},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);main(p.parse_args().config)
