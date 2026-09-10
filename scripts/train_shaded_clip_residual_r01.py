"""Four fixed fits: audited PointNeXt-zero path versus shaded-CLIP residual. No implicit run."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import average_precision_score,f1_score
from src.shaded_clip_residual_head import ShadedClipResidualHead
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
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
 if not x or len(x)!=len(set(x)):raise ValueError('IDs')
 return x
def yload(p,w):
 t=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id',*TARGET_COLUMNS]).set_index('item_id');y=t.loc[w,TARGET_COLUMNS].to_numpy()
 if t.index.duplicated().any() or y.shape!=(len(w),11) or not np.isin(y,[0,1]).all():raise ValueError('labels')
 return y.astype(np.int8)
def rows(cache,idpath,w,width,norm=True):
 loc=pd.Index(ids(idpath)).get_indexer(w)
 if (loc<0).any():raise ValueError('cache IDs')
 x=np.asarray(np.load(cache,mmap_mode='r')[loc],np.float32)
 if x.shape!=(len(w),6,width) or not np.isfinite(x).all():raise ValueError('cache')
 if norm:
  d=np.linalg.norm(x,axis=-1,keepdims=True)
  if (d<=0).any():raise ValueError('norm')
  x=x/d
 return x
def orders(seed,n):
 g=torch.Generator().manual_seed(seed);return [torch.randperm(n,generator=g).numpy().astype(np.int32) for _ in range(40)]
def prediction_slice(v,g,s,ntrain):
 return v[ntrain:],g[ntrain:],s[ntrain:]
def predict(m,v,g,s,enabled):
 m.eval();a=[]
 with torch.inference_mode():
  for i in range(0,len(v),64):
   take=torch.arange(i,min(i+64,len(v)))
   a.append(torch.sigmoid(m(v[take],g[take],s[take],enabled)).cpu().numpy())
 p=np.concatenate(a).astype(np.float32)
 if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('p range')
 return p
def metric(y,p,b,r):
 q=enforce_quality_consistency(p,r['quality']['alpha'],r['quality']['rule']);return {'score':competition_score(y,b),'raw_ap':average_precision_score(y,p,average=None).tolist(),'reconciled_ap':average_precision_score(y,q,average=None).tolist(),'f1':f1_score(y,b,average=None,zero_division=0).tolist(),'tp':((y==1)&(b==1)).sum(0).astype(int).tolist(),'fp':((y==0)&(b==1)).sum(0).astype(int).tolist(),'fn':((y==1)&(b==0)).sum(0).astype(int).tolist()}
def validate(c,path):
 if c['config_path']!=str(path) or c['recipe']!={'epochs':40,'batch_size':64,'learning_rate':.0005,'weight_decay':.01,'threads':4,'interop_threads':1,'width':256,'seeds':[42,43],'arms':['zero','shaded'],'gradient_clip':5.0}:raise ValueError('recipe')
 required={'scripts/train_shaded_clip_residual_r01.py','src/shaded_clip_residual_head.py','src/pointnext_local_residual_head.py','src/frozen_view_head.py','src/block_calibration_v2.py','src/calibration_thresholds.py','src/metrics.py','src/config.py','src/nested_seven_contract.py','src/tabular_pipeline.py','scripts/evaluate_dino_dense_depth_extended.py','scripts/train_pointnext_local_head_r01.py','tests/test_shaded_clip_residual_head.py','tests/test_train_shaded_clip_residual_r01.py',c['manifest'],c['labels'],c['preprocessing'],c['dino_cache'],c['dino_ids'],c['siglip_cache'],c['siglip_ids'],c['shaded_cache'],c['shaded_ids'],'data/clip_l224_shaded_full/config.json','data/clip_l224_shaded_full/train_complete.json',c['historical_predictions'],'experiments/dino/reports/20260910_pointnext_local_head_r01/config.json','experiments/dino/reports/20260910_pointnext_local_head_r01/output/results.json',*(str(Path(c['data_root'])/f'train_{x}.csv') for x in ('features','topology','stat_v1'))}
 if set(c['input_sha256'])!=required:raise ValueError('static input set')
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('pin '+p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=json.loads(a.config.read_text());execution_config_sha=sha(a.config);validate(c,a.config);out=Path(c['output']);models=Path(c['models'])
 if out.exists() or models.exists():raise FileExistsError('fresh outputs')
 parts=json.loads(Path(c['manifest']).read_text())['parts'];tr,cal,screen=[list(map(str,parts[k]['ids'])) for k in ('train','calibration','screen')];allids=tr+cal+screen
 if [len(tr),len(cal),len(screen)]!=[1553,500,1021] or len(set(allids))!=3074:raise ValueError('manifest')
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 d=rows(c['dino_cache'],c['dino_ids'],allids,1536);si=rows(c['siglip_cache'],c['siglip_ids'],allids,2304);v=torch.from_numpy((np.concatenate([d,si],-1)/np.sqrt(2.)).astype(np.float32));s=torch.from_numpy(rows(c['shaded_cache'],c['shaded_ids'],allids,2048));sc=json.loads(Path(c['preprocessing']).read_text())
 if sc['fit_ids_sha256']!=ids_sha256(tr):raise ValueError('geometry fit identity')
 g=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(Path(c['data_root']),'train')[0]),allids,sc));
 with np.load(c['historical_predictions'],allow_pickle=False) as z:hist={k:z[k].copy() for k in z.files}
 if hist['item_id'].astype(str).tolist()!=cal+screen or any(hist[f'zero_seed{seed}_raw'].shape!=(1521,11) or not np.isfinite(hist[f'zero_seed{seed}_raw']).all() or (hist[f'zero_seed{seed}_raw']<0).any() or (hist[f'zero_seed{seed}_raw']>1).any() or hist[f'zero_seed{seed}_binary'].shape!=(1521,11) or hist[f'zero_seed{seed}_binary'].dtype!=np.int8 or not np.isin(hist[f'zero_seed{seed}_binary'],[0,1]).all() for seed in SEEDS):raise ValueError('historical schema/order')
 ytr=yload(c['labels'],tr);pw=torch.from_numpy(((len(tr)-ytr.sum(0))/np.maximum(ytr.sum(0),1))**.5).float().clamp(.75,6);lossfn=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
 out.mkdir(parents=True);models.mkdir(parents=True);raw={'item_id':np.asarray(cal+screen,dtype='U36')};records=[];ixall=torch.arange(len(tr),len(allids));start=time.monotonic()
 for seed in SEEDS:
  torch.manual_seed(seed);np.random.seed(seed);proto=ShadedClipResidualHead();init=copy.deepcopy(proto.state_dict());ip=models/f'initial_seed{seed}.pt';torch.save(init,ip);oo=orders(seed,len(tr));op=out/f'orders_seed{seed}.npz';np.savez_compressed(op,**{f'e{i}':x for i,x in enumerate(oo)})
  for arm in ARMS:
   torch.manual_seed(seed);np.random.seed(seed);m=ShadedClipResidualHead();m.load_state_dict(init,strict=True);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);updates=0
   for epoch,order in enumerate(oo,1):
    m.train()
    for j in range(0,len(order),64):
     take=torch.from_numpy(order[j:j+64]);opt.zero_grad(set_to_none=True);z=m(v[take],g[take],s[take],arm=='shaded');loss=lossfn(z,torch.from_numpy(ytr[order[j:j+64]]).float());
     if not torch.isfinite(loss):raise FloatingPointError('loss')
     loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1
    sch.step()
    if epoch%5==0:
     progress={'pid':os.getpid(),'seed':seed,'arm':arm,'epoch':epoch,'updates':updates,'label_stage':'train_only','seconds':time.monotonic()-start};dump(out/'progress.json',progress);print(json.dumps(progress),flush=True)
   if updates!=1000:raise AssertionError('updates')
   ck=models/f'{arm}_seed{seed}.pt';torch.save({'model':m.state_dict(),'seed':seed,'arm':arm,'epochs':40,'updates':updates,'training_ids':tr,'calibration_ids':cal,'screen_ids':screen,'geometry_preprocessing':sc,'initial_sha256':sha(ip),'orders_sha256':sha(op),'config_sha256':sha(a.config)},ck)
   ev=prediction_slice(v,g,s,len(tr));p=predict(m,*ev,arm=='shaded')
   if p.shape!=(1521,11):raise ValueError('cal_screen raw shape')
   r=ShadedClipResidualHead();r.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model'],strict=True);rp=predict(r,*ev,arm=='shaded');err=float(np.abs(p-rp).max())
   if err!=0.:raise AssertionError('reload')
   k=f'{arm}_seed{seed}';raw[k+'_raw']=p
   if arm=='zero' and not np.array_equal(p,hist[k+'_raw']):raise AssertionError('historical zero raw')
   records.append({'seed':seed,'arm':arm,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'initial_sha256':sha(ip),'orders_sha256':sha(op),'updates':updates,'reload_max_abs':err})
 rawp=out/'raw_all_four_before_calibration_labels.npz';np.savez_compressed(rawp,**raw);dump(out/'training_runs_before_calibration.json',records);dump(out/'raw_complete_before_calibration.json',{'raw_sha256':sha(rawp),'config_sha256':sha(a.config),'records':records,'rows':1521})
 if sha(a.config)!=execution_config_sha:raise ValueError('config changed during fits')
 validate(c,a.config)
 for record in records:
  if sha(record['checkpoint'])!=record['checkpoint_sha256']:raise ValueError('checkpoint changed before calibration')
 ycal=yload(c['labels'],cal);recipes=[];bins={'item_id':raw['item_id']}
 for x in records:
  k=f"{x['arm']}_seed{x['seed']}";r=fit_block_calibration_v2(ycal,raw[k+'_raw'][:500],raw[k+'_raw'][:500,:10]);b=apply_block_calibration_v2(raw[k+'_raw'],raw[k+'_raw'][:,:10],r);bins[k+'_binary']=b
  if x['arm']=='zero' and not np.array_equal(b,hist[k+'_binary']):raise AssertionError('historical zero binary')
  recipes.append({'seed':x['seed'],'arm':x['arm'],'recipe':r})
 binp=out/'recipes_binaries_before_screen_labels.npz';np.savez_compressed(binp,**bins);recipep=out/'calibration_recipes.json';dump(recipep,recipes);dump(out/'frozen_before_screen_labels.json',{'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'recipes_sha256':sha(recipep),'records':records})
 y=yload(c['labels'],screen);metrics={};comp=[]
 for seed in SEEDS:
  for arm in ARMS:
   k=f'{arm}_seed{seed}';r=next(x['recipe'] for x in recipes if x['seed']==seed and x['arm']==arm);metrics[k]=metric(y,raw[k+'_raw'][500:],bins[k+'_binary'][500:],r)
  a0,b0=metrics[f'shaded_seed{seed}'],metrics[f'zero_seed{seed}'];comp.append({'seed':seed,'comparison':'shaded-zero','score_delta':a0['score']['score']-b0['score']['score'],'quality_f1_delta':a0['score']['quality_f1']-b0['score']['quality_f1'],'artefacts_f1_delta':a0['score']['artefacts_f1']-b0['score']['artefacts_f1']})
 frozen=json.loads((out/'frozen_before_screen_labels.json').read_text())
 if sha(rawp)!=frozen['raw_sha256'] or sha(binp)!=frozen['binaries_sha256'] or sha(recipep)!=frozen['recipes_sha256']:raise ValueError('staged artifacts changed')
 payload=dict(raw);payload.update({k:v for k,v in bins.items() if k!='item_id'});np.savez_compressed(out/'predictions.npz',**payload);dump(out/'results.json',{'status':'completed','fits':4,'records':records,'metrics':metrics,'comparisons':comp,'raw_sha256':sha(rawp),'binaries_sha256':sha(binp),'config_sha256':sha(a.config),'input_sha256':c['input_sha256'],'seconds':time.monotonic()-start,'limitations':['Screen is reused development; no arm/seed selection, promotion, refit, blend, or submission.','Shaded CLIP is derived from existing normal-map shading, not new raw data; this is not a standalone CLIP benchmark.']})
if __name__=='__main__':main()
