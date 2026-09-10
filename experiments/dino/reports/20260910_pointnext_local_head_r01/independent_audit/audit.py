import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.train_pointnext_local_head_r01 import ARMS,args_for,cache_rows,fixed_orders,load_points,normalize_points,predict,sha
from src.pointnext_local_residual_head import PointNeXtLocalResidualHead
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.metrics import enforce_quality_consistency
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import ids_sha256

def manual(y,b):
 y=np.asarray(y,bool);b=np.asarray(b,bool);tp=(y&b).sum(0);fp=((~y)&b).sum(0);fn=(y&~b).sum(0);den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.zeros(11,float),where=den>0);sup=y[:,:10].sum(0);af=float(np.dot(f[:10],sup)/sup.sum());return {'quality_f1':float(f[-1]),'artefacts_f1':af,'score':float(10*f[-1]+10*af)},f,tp,fp,fn
def boot(y,a,b,n,seed):
 rng=np.random.default_rng(seed);d=[]
 for _ in range(n):ix=rng.integers(0,len(y),len(y));d.append(manual(y[ix],b[ix])[0]['score']-manual(y[ix],a[ix])[0]['score'])
 return {'n':n,'seed':seed,'mean':float(np.mean(d)),'ci95':np.quantile(d,[.025,.975]).tolist(),'conditional_fixed_predictions':True}
def same_scaler(a,b):
 assert a['fit_ids_sha256']==b['fit_ids_sha256'] and a['fit_rows']==b['fit_rows'] and a['mean_arm']==b['mean_arm']
 for group in ('local','xyz','native_global'):
  for k in ('median','mean','std'):assert np.array_equal(np.asarray(a[group][k],np.float32),np.asarray(b[group][k],np.float32))
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['run_config'];cfg=json.loads(cp.read_text());out=ROOT/cfg['output']
 # Terminal barrier intentionally precedes labels()/target-column extraction.
 rp=out/'results.json';rawp=out/'raw_all_six_before_calibration_labels.npz';frozenp=out/'recipes_binaries_before_screen_labels.npz';predp=out/'predictions.npz';metap=out/'training_runs_before_calibration.json';recp=out/'calibration_recipes.json'
 if not all(p.is_file() for p in (rp,rawp,frozenp,predp,metap,recp)):raise RuntimeError('six-fit run is not terminal')
 primary=json.loads(rp.read_text());runs=json.loads(metap.read_text());recipes=json.loads(recp.read_text());assert primary.get('status')=='completed' and primary.get('fits')==6 and len(runs)==len(recipes)==6
 assert sha(cp)==spec['run_config_sha256'] and sha(ROOT/'scripts/train_pointnext_local_head_r01.py')==spec['runner_sha256'];[(_ for _ in ()).throw(AssertionError(p)) for p,h in cfg['input_sha256'].items() if sha(ROOT/p)!=h]
 parts=json.loads((ROOT/cfg['manifest']).read_text())['parts'];train,cal,screen=[[str(x) for x in parts[k]['ids']] for k in ('train','calibration','screen')];ids=train+cal+screen;assert [len(train),len(cal),len(screen)]==[1553,500,1021] and len(set(ids))==3074
 # Targets are first read here, after terminal six-fit artifacts have passed.
 tab=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id');rawy=tab.loc[ids,TARGET_COLUMNS].to_numpy();assert np.isin(rawy,[0,1]).all();yc=rawy[1553:2053].astype(np.int8);ys=rawy[2053:].astype(np.int8)
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 d=cache_rows(ROOT/cfg['dino_cache'],ROOT/cfg['dino_ids'],ids,1536);s=cache_rows(ROOT/cfg['siglip_cache'],ROOT/cfg['siglip_ids'],ids,2304);visual=(np.concatenate([d,s],-1)/np.sqrt(2.)).astype(np.float32)
 gsc=json.loads((ROOT/cfg['preprocessing']).read_text());assert gsc['fit_ids_sha256']==ids_sha256(train);g=transform_geometry(cleaned_geometry(assemble(ROOT/cfg['data_root'],'train')[0]),ids,gsc)
 points,point_hash=load_points(cfg,ids);local,mean,xyz,global_,psc=normalize_points(points['local'],points['positions'],points['global'],points['mask'],1553);psc['fit_ids_sha256']=ids_sha256(train);savedprep=json.loads((out/'preprocessing.json').read_text());same_scaler(psc,savedprep['point']);assert savedprep['geometry']==gsc and savedprep['point_artifact_sha256']==point_hash
 t={'visual':torch.from_numpy(visual),'geometry':torch.from_numpy(g),'local':torch.from_numpy(local),'local_mean':torch.from_numpy(mean),'xyz':torch.from_numpy(xyz),'native_global':torch.from_numpy(global_),'mask':torch.from_numpy(points['mask'])};ix=torch.arange(1553,3074)
 raw=np.load(rawp,allow_pickle=False);frozen=np.load(frozenp,allow_pickle=False);pred=np.load(predp,allow_pickle=False);assert np.array_equal(raw['item_id'].astype(str),np.asarray(cal+screen)) and np.array_equal(frozen['item_id'],raw['item_id']) and np.array_equal(pred['item_id'],raw['item_id'])
 by={};records=[]
 for seed in (42,43):
  op=out/f'seed{seed}_orders.npz';oz=np.load(op);orders=fixed_orders(seed,1553);assert all(np.array_equal(oz[f'epoch{i+1}'],x) for i,x in enumerate(orders));initial=ROOT/cfg['models']/f'initial_seed{seed}.pt'
  for arm in ARMS:
   key=f'{arm}_seed{seed}';run=next(x for x in runs if x['arm']==arm and x['seed']==seed);ckp=Path(run['checkpoint']);ck=torch.load(ckp,map_location='cpu',weights_only=False);assert sha(ckp)==run['checkpoint_sha256'];assert ck['seed']==seed and ck['arm']==arm and ck['epochs']==40 and ck['training_ids']==train and ck['calibration_ids']==cal and ck['screen_ids']==screen and ck['config_sha256']==sha(cp);assert ck['initial_sha256']==run['initial_sha256']==sha(initial) and ck['orders_sha256']==run['orders_sha256']==sha(op);assert run['updates']==run['expected_updates']==1000 and run['training_ids_sha256']==ids_sha256(train);assert ck['geometry_preprocessing']==gsc;same_scaler(ck['point_preprocessing'],psc)
   m=PointNeXtLocalResidualHead(width=256);m.load_state_dict(ck['model'],strict=True);p=predict(m,t,arm,ix);assert np.array_equal(p,raw[key+'_raw']) and np.array_equal(p,pred[key+'_raw'])
   recipe=next(x['recipe'] for x in recipes if x['arm']==arm and x['seed']==seed);assert recipe==fit_block_calibration_v2(yc,p[:500],p[:500,:10]);b=apply_block_calibration_v2(p,p[:,:10],recipe);assert np.array_equal(b,frozen[key+'_binary']) and np.array_equal(b,pred[key+'_binary']);stored=primary['metrics'][key];score,f,tp,fp,fn=manual(ys,b[500:]);assert all(abs(score[k]-stored['score'][k])<=1e-12 for k in score);assert np.allclose(f,stored['label_f1'],rtol=0,atol=1e-15);assert np.array_equal(tp,stored['tp']) and np.array_equal(fp,stored['fp']) and np.array_equal(fn,stored['fn']);assert np.array_equal(average_precision_score(ys,p[500:],average=None),stored['raw_ap']);recon=enforce_quality_consistency(p[500:],recipe['quality']['alpha'],recipe['quality']['rule']);assert np.array_equal(average_precision_score(ys,recon,average=None),stored['reconciled_ap']);by[(seed,arm)]=b[500:];records.append({'seed':seed,'arm':arm,'raw_replay_max_abs':0.0,'manual_score':score,'checkpoint_sha256':sha(ckp),'exact':True})
 result={'status':'passed','records':records,'comparisons':{}}
 for seed in (42,43):
  for left,right in (('local','mean'),('local','zero')):
   delta=manual(ys,by[(seed,left)])[0]['score']-manual(ys,by[(seed,right)])[0]['score'];stored=next(x for x in primary['comparisons'] if x['seed']==seed and x['comparison']==left+'-'+right);assert abs(delta-stored['score_delta'])<=1e-12;result['comparisons'][f'{left}-{right}_seed{seed}']={'delta':delta,'bootstrap':boot(ys,by[(seed,right)],by[(seed,left)],spec['bootstrap_replicates'],spec['bootstrap_seed']+seed+(0 if right=='mean' else 100))}
 (sp.parent/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);main(ap.parse_args().config)
