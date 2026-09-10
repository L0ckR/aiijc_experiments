"""CPU-only terminal audit of the native PointNeXt 3074 cache; no labels/GPU."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[5]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main(sp):
 spec=json.loads(sp.read_text());cp=ROOT/spec['run_config'];cfg=json.loads(cp.read_text());report=ROOT/cfg['report'];out=Path(cfg['output']);rp=report/'results.json';complete=out/'complete.json'
 if not rp.is_file() or not complete.is_file():raise RuntimeError('producer is not terminal')
 result=json.loads(rp.read_text());external=json.loads(complete.read_text())
 if result.get('status')!='completed' or result.get('complete') is not True or external!=result:raise RuntimeError('terminal result/complete mismatch')
 pid=int(result['pid'])
 if Path('/proc') .joinpath(str(pid)).exists():raise RuntimeError('recorded producer process is still present')
 assert sha(cp)==spec['run_config_sha256'] and sha(ROOT/'scripts/extract_pointnext_native_local3074_r01.py')==spec['runner_sha256']
 assert result['config_sha256']==sha(cp) and result['source_sha256']==cfg['input_sha256']
 for group in ('input_sha256','converter_sha256'):
  for p,h in cfg[group].items():assert sha(ROOT/p)==h,(group,p)
 for p,h in json.loads((ROOT/cfg['native_manifest']).read_text()).items():assert sha(ROOT/p)==h,p
 manifest=json.loads((ROOT/cfg['manifest']).read_text());train,cal,screen=[list(map(str,manifest['parts'][k]['ids'])) for k in ('train','calibration','screen')];ids=train+cal+screen
 assert [len(train),len(cal),len(screen)]==[1553,500,1021] and len(ids)==len(set(ids))==3074
 saved_ids=pd.read_csv(out/'ids.csv',dtype={'item_id':str});assert saved_ids.columns.tolist()==['item_id'] and saved_ids.item_id.tolist()==ids and saved_ids.item_id.is_unique
 assert set(result['output_sha256'])=={'local.npy','global.npy','positions.npy','mask.npy','ids.csv'}
 for name,h in result['output_sha256'].items():assert sha(out/name)==h,name
 arrays={k:np.load(out/(k+'.npy'),mmap_mode='r') for k in ('local','global','positions','mask')};expected={'local':((3074,64,1024),np.float32),'global':((3074,1024),np.float32),'positions':((3074,64,3),np.float32),'mask':((3074,64),np.bool_)}
 for k,a in arrays.items():shape,dtype=expected[k];assert a.shape==shape and a.dtype==dtype and np.isfinite(a).all();assert sha(out/(k+'.npy'))==result['output_sha256'][k+'.npy']
 assert arrays['mask'].all();assert np.all(np.linalg.norm(arrays['local'],axis=(1,2))>0) and np.all(np.linalg.norm(arrays['global'],axis=1)>0)
 assert result['rows']==3074 and result['labels_read'] is False and result['known16_exact'] is True and result['shape']=={k:list(a.shape) for k,a in arrays.items()} and result['dtype']=={k:str(a.dtype) for k,a in arrays.items()}
 recs=result['row_diagnostics'];assert [r['item_id'] for r in recs]==ids;norm_errors={'local':0.0,'global':0.0}
 for i,r in enumerate(recs):
  for key in ('local','global'):
   norm=float(np.linalg.norm(np.asarray(arrays[key][i],dtype=np.float64)));saved=r[key+'_norm'];assert np.isclose(saved,norm,rtol=spec['diagnostic_norm_rtol'],atol=spec['diagnostic_norm_atol']);norm_errors[key]=max(norm_errors[key],abs(saved-norm))
 points=json.loads((ROOT/cfg['point_complete']).read_text());assert points['complete'] is True and len(points['ids'])==len(set(points['ids']));lookup={x:i for i,x in enumerate(points['ids'])};pa=np.load((ROOT/cfg['point_complete']).parent/'points.npy',mmap_mode='r');recomputed={i:hashlib.sha256(np.array(pa[lookup[i]],copy=True).tobytes()).hexdigest() for i in ids};assert recomputed==result['point_row_sha256']=={i:points['point_row_sha256'][i] for i in ids}
 parity=[]
 for i,item in enumerate(ids[:16]):
  with np.load(ROOT/cfg['resource_output']/(item+'.npz'),allow_pickle=False) as z:
   assert str(z['item_id'])==item
   for k in ('local','global','positions','mask'):assert np.array_equal(arrays[k][i],z[k]),(item,k)
   mean=np.asarray(arrays['local'][i]).mean(0);assert np.array_equal(mean,z['stage_mean']);assert np.array_equal(np.broadcast_to(mean,arrays['local'][i].shape),z['pooled_stage_control'])
   parity.append({'item_id':item,'retained_fields_exact':['local','global','positions','mask'],'derived_mean_exact':True})
 known=json.loads((report/'known16_replay.json').read_text());assert known['status']=='passed' and known['exact'] is True and [x['item_id'] for x in known['rows']]==ids[:16]
 audit={'status':'passed','rows':3074,'partition_sizes':[1553,500,1021],'ordered_unique_ids':True,'dtypes_shapes_finite_nonzero_masks':True,'point_input_row_hashes_exact':True,'row_diagnostics_within_tolerance':True,'diagnostic_norm_maxabs':norm_errors,'diagnostic_norm_rtol':spec['diagnostic_norm_rtol'],'diagnostic_norm_atol':spec['diagnostic_norm_atol'],'known16_retained_and_derived_exact':parity,'producer_all3074_gpu_replay_claimed':False,'scope':'CPU artifact audit; the producer resource proved first16 encode replay only. Scalar norm diagnostics use float64 recomputation vs producer float32; raw arrays/hashes remain exact.'}
 (sp.parent/'results.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);main(ap.parse_args().config)
