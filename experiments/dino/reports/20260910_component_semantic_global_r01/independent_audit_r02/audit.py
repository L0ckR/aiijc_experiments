import argparse,copy,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.train_component_semantic_global_r02 import (ARMS,arguments,evaluate,fixed_orders,labels,load_parts,predict,select_cache,sha)
from src.component_semantic_global_head import ComponentSemanticGlobalHead
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import competition_score
from src.nested_seven_contract import ids_sha256

def state_sha(s):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in s.values())).hexdigest()
def manual(y,b):
 y=np.asarray(y,bool);b=np.asarray(b,bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&(~b)).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11,float),where=den!=0);support=y[:,:10].sum(0);af=float(np.dot(f[:10],support)/support.sum());return {'quality_f1':float(f[-1]),'artefacts_f1':af,'score':float(10*f[-1]+10*af)},f,tp,fp,fn
def boot(y,a,b,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):
  i=rng.integers(0,len(y),len(y));d.append(manual(y[i],b[i])[0]['score']-manual(y[i],a[i])[0]['score'])
 return {'n':n,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def main(sp):
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);spec=json.loads(sp.read_text());cp=ROOT/spec['run_config'];cfg=json.loads(cp.read_text());assert sha(cp)==spec['run_config_sha256'];assert sha(ROOT/'scripts/train_component_semantic_global_r02.py')==spec['runner_sha256'];[(_ for _ in ()).throw(AssertionError(p)) for p,h in cfg['input_sha256'].items() if sha(ROOT/p)!=h]
 out=ROOT/cfg['output'];primary=json.loads((out/'results.json').read_text());runs=json.loads((out/'training_runs_before_calibration.json').read_text());recipes=json.loads((out/'calibration_recipes.json').read_text());assert primary['status']=='completed' and len(runs)==6 and len(recipes)==6
 parts=json.loads((ROOT/cfg['manifest']).read_text())['parts'];train,cal,screen=[[str(x) for x in parts[k]['ids']] for k in ('train','calibration','screen')];ids=train+cal+screen;assert [len(train),len(cal),len(screen)]==[1553,500,1021] and len(set(ids))==3074
 yall=labels(ROOT/cfg['labels'],ids);yt,yc,ys=yall[:1553],yall[1553:2053],yall[2053:]
 d=select_cache(ROOT/cfg['dino_cache'],ROOT/cfg['dino_ids'],ids,1536);s=select_cache(ROOT/cfg['siglip_cache'],ROOT/cfg['siglip_ids'],ids,2304);glob=(np.concatenate([d,s],-1)/np.sqrt(2.)).astype(np.float32);comp=load_parts(cfg,ids);sc=json.loads((ROOT/cfg['preprocessing']).read_text());assert sc['fit_ids_sha256']==ids_sha256(train);g=transform_geometry(cleaned_geometry(assemble(ROOT/cfg['data_root'],'train')[0]),ids,sc)
 tensors={'global':torch.from_numpy(glob),'whole':torch.from_numpy(comp['whole']),'part':torch.from_numpy(comp['part']),'zero':torch.zeros_like(torch.from_numpy(comp['part'])),'geometry':torch.from_numpy(g),'relation':torch.from_numpy(comp['relation']),'slot_valid':torch.from_numpy(comp['slot_valid']),'visual_valid':torch.from_numpy(comp['visual_valid'])};idx=torch.arange(1553,3074)
 raw=np.load(out/'raw_all_arms_before_calibration_labels.npz',allow_pickle=False);frozen=np.load(out/'recipes_binaries_before_screen_labels.npz',allow_pickle=False);saved=np.load(out/'predictions.npz',allow_pickle=False);assert np.array_equal(raw['item_id'].astype(str),np.asarray(cal+screen));assert np.array_equal(frozen['item_id'].astype(str),np.asarray(cal+screen))
 report=[];by={}
 for seed in (42,43):
  torch.manual_seed(seed);np.random.seed(seed);init=ComponentSemanticGlobalHead();expected=state_sha(init.state_dict());op=out/f'seed{seed}_orders.npz';oz=np.load(op);orders=fixed_orders(seed,1553);assert all(np.array_equal(oz[f'epoch{i+1}'],x) for i,x in enumerate(orders))
  initfile=ROOT/cfg['models']/f'initial_seed{seed}.pt';assert state_sha(torch.load(initfile,map_location='cpu',weights_only=False))==expected
  for arm in ARMS:
   run=next(x for x in runs if x['seed']==seed and x['arm']==arm);ckp=ROOT/cfg['models']/f'{arm}_seed{seed}.pt';ck=torch.load(ckp,map_location='cpu',weights_only=False);assert ck['seed']==seed and ck['arm']==arm and ck['training_ids']==train and ck['calibration_ids']==cal and ck['screen_ids']==screen and ck['preprocessing']==sc;assert ck['config_sha256']==sha(cp);assert sha(ckp)==run['checkpoint_sha256'];assert ck['initial_sha256']==run['initial_sha256']==sha(initfile);assert ck['orders_sha256']==run['orders_sha256']==sha(op);assert run['training_ids_sha256']==ids_sha256(train)
   m=ComponentSemanticGlobalHead();m.load_state_dict(ck['model']);p=predict(m,tensors,arm,idx);key=f'{arm}_seed{seed}_raw';assert np.array_equal(p,raw[key]) and np.array_equal(p,saved[key])
   recipe=next(x['recipe'] for x in recipes if x['seed']==seed and x['arm']==arm);r2=fit_block_calibration_v2(yc,p[:500],p[:500,:10]);assert recipe==r2;b=apply_block_calibration_v2(p,p[:,:10],r2);bkey=f'{arm}_seed{seed}_binary';assert np.array_equal(b,frozen[bkey]) and np.array_equal(b,saved[bkey]);metric=evaluate(ys,p[500:],b[500:],r2);pr=next(x['screen'] for x in primary['records'] if x['seed']==seed and x['arm']==arm);assert metric==pr;ms,f,tp,fp,fn=manual(ys,b[500:]);assert all(abs(ms[k]-pr['score'][k])<=2e-15 for k in ms);assert np.array_equal(tp,np.asarray(pr['tp'])) and np.array_equal(fp,np.asarray(pr['fp'])) and np.array_equal(fn,np.asarray(pr['fn']));assert np.array_equal(f,np.asarray(pr['label_f1']));by[(seed,arm)]=b[500:];report.append({'seed':seed,'arm':arm,'raw_replay_max_abs':0.0,'checkpoint_sha256':sha(ckp),'manual_score':ms,'manual_vs_sklearn_max_abs':max(abs(ms[k]-pr['score'][k]) for k in ms),'exact_all_discrete':True})
 result={'status':'passed','records':report,'comparisons':{}}
 for seed in (42,43):
  for a,b in [('part','whole'),('part','zero'),('whole','zero')]:
   delta=manual(ys,by[(seed,a)])[0]['score']-manual(ys,by[(seed,b)])[0]['score'];stored=next(x for x in primary['comparisons'] if x['seed']==seed and x['comparison']==a+'-'+b);assert abs(delta-stored['score_delta'])<=4e-15;result['comparisons'][f'{a}-{b}_seed{seed}']={'delta':delta,'bootstrap':boot(ys,by[(seed,b)],by[(seed,a)],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed)}
 (sp.parent/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);main(ap.parse_args().config)
