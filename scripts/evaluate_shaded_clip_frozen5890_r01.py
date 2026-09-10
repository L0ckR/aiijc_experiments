"""Frozen four-model shaded-CLIP evaluation on canonical 5890 complement; no fit/recalibration."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from src.shaded_clip_residual_head import ShadedClipResidualHead
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score,enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.tabular_pipeline import assemble,cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
ARMS=('zero','shaded');SEEDS=(42,43)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def ids(p):
 x=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist()
 if not x or len(x)!=len(set(x)):raise ValueError('duplicate/empty IDs')
 return x
def validate_prediction(p,n):
 if p.shape!=(n,11) or p.dtype!=np.float32 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('prediction shape/dtype/range')
def validate_binary(b,n):
 if b.shape!=(n,11) or b.dtype!=np.int8 or not np.isfinite(b).all() or not np.isin(b,[0,1]).all():raise ValueError('binary shape/dtype')
def rows(cache,idp,w,width,norm=True):
 loc=pd.Index(ids(idp)).get_indexer(w)
 if (loc<0).any():raise ValueError('cache IDs')
 x=np.asarray(np.load(cache,mmap_mode='r')[loc],np.float32)
 if x.shape!=(len(w),6,width) or not np.isfinite(x).all():raise ValueError('cache')
 if norm:
  n=np.linalg.norm(x,axis=-1,keepdims=True)
  if (n<=0).any():raise ValueError('norm')
  x=x/n
 return x
def predict(m,v,g,s,e):
 m.eval();a=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):
   ix=torch.arange(i,min(i+64,len(v)));a.append(torch.sigmoid(m(v[ix],g[ix],s[ix],e)).cpu().numpy())
 p=np.concatenate(a).astype(np.float32);validate_prediction(p,len(v));return p
def yload(p,w):
 t=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id');y=t.loc[w,TARGET_COLUMNS].to_numpy()
 if y.shape!=(len(w),11) or not np.isin(y,[0,1]).all():raise ValueError('labels')
 return y.astype(np.int8)
def met(y,p,b,r):
 q=enforce_quality_consistency(p,r['quality']['alpha'],r['quality']['rule']);return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,q,average=None).tolist(),'f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());out=Path(c['output'])
 if out.exists():raise FileExistsError('fresh output')
 start_config_sha=sha(a.config)
 def pins():
  if sha(a.config)!=start_config_sha:raise ValueError('config changed')
  for p,h in c['input_sha256'].items():
   if sha(p)!=h:raise ValueError('pin '+p)
 pins()
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 parts=json.loads(Path(c['manifest']).read_text())['parts'];tr,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')];known=tr+cal+screen;allids=ids(c['labels']);ext=[x for x in allids if x not in set(known)];rep=cal[:64]
 if [len(tr),len(cal),len(screen)]!=[1553,500,1021] or len(allids)!=8964 or len(set(allids))!=8964 or len(ext)!=5890 or len(set(ext))!=5890 or set(known)&set(ext) or set(known)|set(ext)!=set(allids):raise ValueError('partition')
 use=rep+ext;d=rows(c['dino_cache'],c['dino_ids'],use,1536);si=rows(c['siglip_cache'],c['siglip_ids'],use,2304);v=torch.from_numpy((np.concatenate([d,si],-1)/np.sqrt(2.)).astype(np.float32));s=torch.from_numpy(rows(c['shaded_cache'],c['shaded_ids'],use,2048));sc=json.loads(Path(c['preprocessing']).read_text());g=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(Path(c['data_root']),'train')[0]),use,sc))
 if sc['fit_ids_sha256']!=ids_sha256(tr):raise ValueError('scaler')
 audit=json.loads(Path(c['source_audit']).read_text())
 if audit.get('status') not in ('passed','completed','PASS'):raise ValueError('source audit status')
 with np.load(c['source_predictions'],allow_pickle=False) as z:src={k:z[k].copy() for k in z.files}
 if src['item_id'].astype(str).tolist()!=cal+screen:raise ValueError('source IDs')
 recipes=json.loads(Path(c['source_recipes']).read_text());rm={(x['seed'],x['arm']):x['recipe'] for x in recipes};out.mkdir(parents=True);raw={'item_id':np.asarray(ext,dtype='U36')};bins={'item_id':raw['item_id']};records=[]
 for seed in SEEDS:
  for arm in ARMS:
   ck=Path(c['models'])/f'{arm}_seed{seed}.pt';z=torch.load(ck,map_location='cpu',weights_only=False)
   if z['seed']!=seed or z['arm']!=arm or z['training_ids']!=tr or z['calibration_ids']!=cal or z['screen_ids']!=screen or z['updates']!=1000 or z['epochs']!=40 or z['geometry_preprocessing']!=sc or z['config_sha256']!=c['source_config_sha256']:raise ValueError('checkpoint')
   m=ShadedClipResidualHead();m.load_state_dict(z['model'],strict=True);p=predict(m,v,g,s,arm=='shaded');r=ShadedClipResidualHead();r.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True);rp=predict(r,v,g,s,arm=='shaded');err=float(np.abs(p-rp).max())
   fullbin=apply_block_calibration_v2(p,p[:,:10],rm[(seed,arm)])
   if err!=0 or not np.array_equal(p[:64],src[f'{arm}_seed{seed}_raw'][:64]) or not np.array_equal(fullbin[:64],src[f'{arm}_seed{seed}_binary'][:64]):raise AssertionError('known64 raw/binary replay')
   raw[f'{arm}_seed{seed}_raw']=p[64:];bins[f'{arm}_seed{seed}_binary']=fullbin[64:];validate_prediction(raw[f'{arm}_seed{seed}_raw'],5890);validate_binary(bins[f'{arm}_seed{seed}_binary'],5890);records.append({'seed':seed,'arm':arm,'checkpoint_sha256':sha(ck),'reload_max_abs':err,'known64_exact':True})
 rawp=out/'raw_all_four_before_labels.npz';binp=out/'binaries_all_four_before_labels.npz';np.savez_compressed(rawp,**raw);np.savez_compressed(binp,**bins);dump(out/'frozen_records_before_labels.json',records);dump(out/'prediction_complete_before_labels.json',{'rows':5890,'ids_sha256':ids_sha256(ext),'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'records':records,'config_sha256':start_config_sha,'source_recipes_sha256':sha(c['source_recipes'])})
 manifest=json.loads((out/'prediction_complete_before_labels.json').read_text())
 pins()
 if sha(rawp)!=manifest['raw_sha256'] or sha(binp)!=manifest['binaries_sha256'] or sha(a.config)!=start_config_sha or sha(c['source_recipes'])!=manifest['source_recipes_sha256'] or any(sha(Path(c['models'])/f'{arm}_seed{seed}.pt')!=rec['checkpoint_sha256'] for rec in records for seed,arm in [(rec['seed'],rec['arm'])]):raise ValueError('staged provenance changed')
 y=yload(c['labels'],ext);metrics={};comp=[]
 for seed in SEEDS:
  for arm in ARMS:metrics[f'{arm}_seed{seed}']=met(y,raw[f'{arm}_seed{seed}_raw'],bins[f'{arm}_seed{seed}_binary'],rm[(seed,arm)])
  x,z=metrics[f'shaded_seed{seed}'],metrics[f'zero_seed{seed}'];comp.append({'seed':seed,'comparison':'shaded-zero','score_delta':x['score']['score']-z['score']['score'],'quality_f1_delta':x['score']['quality_f1']-z['score']['quality_f1'],'artefacts_f1_delta':x['score']['artefacts_f1']-z['score']['artefacts_f1']})
 pins()
 if sha(rawp)!=manifest['raw_sha256'] or sha(binp)!=manifest['binaries_sha256']:raise ValueError('staged predictions changed')
 payload=dict(raw);payload.update({k:v for k,v in bins.items() if k!='item_id'});np.savez_compressed(out/'predictions.npz',**payload);dump(out/'results.json',{'status':'completed','rows':5890,'records':records,'metrics':metrics,'comparisons':comp,'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'config_sha256':sha(a.config),'limitations':['Reused development5890, not pristine validation. No fit, calibration or threshold change, selection, blend, refit or submission.']})
if __name__=='__main__':main()
