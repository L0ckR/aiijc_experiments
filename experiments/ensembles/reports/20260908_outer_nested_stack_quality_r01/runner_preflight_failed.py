#!/usr/bin/env python3
"""Strict outer-nested CPU stack and isolated quality-method comparison."""
from __future__ import annotations
import argparse,hashlib,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib,numpy as np,pandas as pd,torch
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.block_calibration_v2 import fit_block_calibration_v2,apply_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.config import TARGET_COLUMNS
from src.metrics import competition_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lg(p):p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(1)
def fit_head(x,y,fit,seed,c):
 seed_all(seed);med=np.nanmedian(x[fit],0);med[~np.isfinite(med)]=0;xf=np.where(np.isfinite(x[fit]),x[fit],med);mean=xf.mean(0,dtype=np.float64).astype('f4');std=xf.std(0,dtype=np.float64).clip(1e-6).astype('f4')
 model=torch.nn.Linear(x.shape[1],11);opt=torch.optim.AdamW(model.parameters(),lr=c['base_lr'],weight_decay=c['base_weight_decay']);pos=y[fit].sum(0);pw=torch.tensor(np.sqrt((len(fit)-pos)/np.maximum(pos,1)).clip(.75,6),dtype=torch.float32);lossfn=torch.nn.BCEWithLogitsLoss(pos_weight=pw);rng=np.random.default_rng(seed)
 for _ in range(c['base_epochs']):
  order=fit[rng.permutation(len(fit))]
  for start in range(0,len(fit),c['base_batch']):
   ix=order[start:start+c['base_batch']];xb=torch.from_numpy(((np.where(np.isfinite(x[ix]),x[ix],med)-mean)/std).astype('f4'));yb=torch.from_numpy(y[ix].astype('f4'));opt.zero_grad(set_to_none=True);loss=lossfn(model(xb),yb)
   if not torch.isfinite(loss):raise ValueError('nonfinite loss')
   loss.backward();opt.step()
 return {'model':model,'median':med.astype('f4'),'mean':mean,'std':std}
@torch.inference_mode()
def pred(state,x,ix):
 state['model'].eval();z=np.where(np.isfinite(x[ix]),x[ix],state['median']);return torch.sigmoid(state['model'](torch.from_numpy(((z-state['mean'])/state['std']).astype('f4')))).numpy().astype(float)
def save_head(path,state,fit_ids,val_ids,source,seed):torch.save({'state_dict':state['model'].state_dict(),'median':state['median'],'mean':state['mean'],'std':state['std'],'fit_ids':fit_ids,'prediction_ids':val_ids,'source':source,'seed':seed},path)
def fit_one(x,y,fit,cols,class_weight='balanced'):
 if np.unique(y[fit]).size<2:return float(y[fit][0])
 m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,solver='liblinear',class_weight=class_weight,max_iter=300,random_state=20260908));m.fit(x[fit][:,cols],y[fit]);return m
def pp(m,x,cols):return np.full(len(x),m) if isinstance(m,float) else m.predict_proba(x[:,cols])[:,1]
def fit_meta(x,y,fit,cross):
 return [fit_one(x,y[:,j],fit,list(range(33)) if cross else [j,j+11,j+22]) for j in range(11)]
def pred_meta(models,x,cross):return np.column_stack([pp(m,x,list(range(33)) if cross else [j,j+11,j+22]) for j,m in enumerate(models)])
def mix(parts):
 s,d,g=parts;return .5*s+.5*d,.45*s[:,:10]+.45*d[:,:10]+.1*g[:,:10]
def qbin(y,qc,qh):t=float(optimize_f1_thresholds(y[:,[10]],qc[:,None])[0]);return (qh>=t).astype('u1'),t
def boot(y,a,b,seed,n):
 r=np.random.default_rng(seed);v=[]
 for _ in range(n):
  ix=r.integers(0,len(y),len(y));v.append(competition_score(y[ix],a[ix])['score']-competition_score(y[ix],b[ix])['score'])
 return np.quantile(v,[.025,.975]).tolist()
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a=a.parse_args();c=json.loads(a.config.read_text());out=Path(c['output']);models=Path(c['models'])
 if (out/'results.json').exists() or models.exists():raise FileExistsError('fresh outputs required')
 for p,h in c['input_sha256'].items():
  if sha(p)!=h:raise ValueError('hash '+p)
 s=np.load(c['siglip'],allow_pickle=False);d=np.load(c['dino'],allow_pickle=False);ids=s['ids'].astype(str);y=s['labels'].astype('i1')
 if len(ids)!=8964 or len(set(ids))!=8964 or not np.array_equal(ids,d['ids'].astype(str)) or not np.array_equal(y,d['labels'].astype('i1')):raise ValueError('package mismatch')
 yl=pd.read_csv(c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy('i1');fold=pd.read_csv(c['folds'],dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy(int)
 if not np.array_equal(y,yl) or set(fold)!={0,1,2}:raise ValueError('labels/folds mismatch')
 raw=pd.read_csv(c['geometry'],dtype={'item_id':str}).set_index('item_id').loc[ids,c['geometry_columns']].replace([np.inf,-np.inf],np.nan).to_numpy('f4');xs=[np.c_[s['images'].mean(1),s['images'].std(1)].astype('f4'),np.c_[d['images'].mean(1),d['images'].std(1)].astype('f4'),raw];names=['siglip','dino','geometry']
 arms=('baseline','same_label','cross_label','quality_direct','quality_product_raw','quality_max_raw','quality_product_platt','quality_max_platt','quality_defect_lr','quality_learned');bins={k:np.zeros((len(y),11),'u1') for k in arms};scores={k:np.zeros(len(y),'f4') for k in arms if k.startswith('quality_')};rawfull={k:np.zeros((len(y),11),'f4') for k in ('baseline','same_label','cross_label')};records=[];splits=[];saved={};models.mkdir(parents=True);start=time.monotonic()
 for outer in range(3):
  held=np.flatnonzero(fold==outer);ot=np.flatnonzero(fold!=outer);split=list(MultilabelStratifiedKFold(3,shuffle=True,random_state=c['split_seed']+outer).split(ot,y[ot]));cal_local=split[0][1];dev_local=np.setdiff1d(np.arange(len(ot)),cal_local);dev=ot[dev_local];cal=ot[cal_local]
  if set(dev)&set(cal) or set(dev)&set(held) or set(cal)&set(held):raise RuntimeError('split leak')
  inner=list(MultilabelStratifiedKFold(3,shuffle=True,random_state=c['inner_seed']+outer).split(dev,y[dev]));oof=[np.zeros((len(dev),11)) for _ in xs]
  for k,(fl,vl) in enumerate(inner):
   fit=dev[fl];val=dev[vl]
   assert not(set(ids[fit])&(set(ids[cal])|set(ids[held])))
   for si,x in enumerate(xs):
    st=fit_head(x,y,fit,c['base_seed']+outer*1000+k*10+si,c);oof[si][vl]=pred(st,x,val);path=models/f'outer{outer}_{names[si]}_inner{k}.pt';save_head(path,st,ids[fit].tolist(),ids[val].tolist(),names[si],c['base_seed']+outer*1000+k*10+si)
  mx=np.concatenate([lg(x) for x in oof],1);same=fit_meta(mx,y[dev],np.arange(len(dev)),False);cross=fit_meta(mx,y[dev],np.arange(len(dev)),True);qdev,ddev=mix(oof)
  platt=[fit_one(lg(ddev),y[dev,j],np.arange(len(dev)),[j],None) for j in range(10)];defect_lr=fit_one(lg(ddev),y[dev,10],np.arange(len(dev)),list(range(10)),None)
  final=[]
  for si,x in enumerate(xs):
   st=fit_head(x,y,dev,c['base_seed']+outer*1000+500+si,c);final.append((pred(st,x,cal),pred(st,x,held)));path=models/f'outer{outer}_{names[si]}_dev.pt';save_head(path,st,ids[dev].tolist(),(ids[cal].tolist()+ids[held].tolist()),names[si],c['base_seed']+outer*1000+500+si)
  cp=[x[0] for x in final];hp=[x[1] for x in final];qc,dc=mix(cp);qh,dh=mix(hp);mcal=np.concatenate([lg(x) for x in cp],1);mheld=np.concatenate([lg(x) for x in hp],1);samec,sameh=pred_meta(same,mcal,False),pred_meta(same,mheld,False);crossc,crossh=pred_meta(cross,mcal,True),pred_meta(cross,mheld,True)
  for name,qc0,dc0,qh0,dh0 in [('baseline',qc,dc,qh,dh),('same_label',samec,samec[:,:10],sameh,sameh[:,:10]),('cross_label',crossc,crossc[:,:10],crossh,crossh[:,:10])]:
   recipe=fit_block_calibration_v2(y[cal],qc0,dc0);b=apply_block_calibration_v2(qh0,dh0,recipe);bins[name][held]=b;rawfull[name][held]=qh0;records.append({'outer':outer,'arm':name,'recipe':recipe,'metrics':competition_score(y[held],b)});saved[f'o{outer}_{name}_cal_q']=qc0;saved[f'o{outer}_{name}_cal_d']=dc0;saved[f'o{outer}_{name}_held_q']=qh0;saved[f'o{outer}_{name}_held_d']=dh0
  fixed=bins['baseline'][held,:10];plc=np.column_stack([pp(m,lg(dc),[j]) for j,m in enumerate(platt)]);plh=np.column_stack([pp(m,lg(dh),[j]) for j,m in enumerate(platt)]);qmethods={'quality_direct':(qc[:,10],qh[:,10]),'quality_product_raw':(np.prod(1-dc,1),np.prod(1-dh,1)),'quality_max_raw':(1-dc.max(1),1-dh.max(1)),'quality_product_platt':(np.prod(1-plc,1),np.prod(1-plh,1)),'quality_max_platt':(1-plc.max(1),1-plh.max(1)),'quality_defect_lr':(pp(defect_lr,lg(dc),list(range(10))),pp(defect_lr,lg(dh),list(range(10)))),'quality_learned':(crossc[:,10],crossh[:,10])}
  for name,(a0,h0) in qmethods.items():
   qb,t=qbin(y[cal],a0,h0);bins[name][held,:10]=fixed;bins[name][held,10]=qb;scores[name][held]=h0;records.append({'outer':outer,'arm':name,'threshold':t,'metrics':competition_score(y[held],bins[name][held])});saved[f'o{outer}_{name}_cal_score']=a0;saved[f'o{outer}_{name}_held_score']=h0
  bundle=models/f'outer{outer}_meta.joblib';joblib.dump({'same':same,'cross':cross,'defect_platt':platt,'quality_defect_lr':defect_lr,'fit_ids':ids[dev].tolist(),'calibration_ids':ids[cal].tolist(),'held_ids':ids[held].tolist()},bundle)
  for si,x in enumerate(oof):saved[f'o{outer}_{names[si]}_dev_oof']=x
  splits.append({'outer':outer,'development':ids[dev].tolist(),'calibration':ids[cal].tolist(),'held':ids[held].tolist(),'inner':[{'fit':ids[dev[fl]].tolist(),'validation':ids[dev[vl]].tolist()} for fl,vl in inner]})
 baseline=bins['baseline'];pooled={}
 for i,(name,b) in enumerate(bins.items()):
  qscore=rawfull[name][:,10] if name in rawfull else scores[name];met=competition_score(y,b);pooled[name]={'metrics':met,'quality_ap':float(average_precision_score(y[:,10],qscore)),'delta_vs_baseline':met['score']-competition_score(y,baseline)['score'],'conditional_bootstrap95':([0.,0.] if name=='baseline' else boot(y,b,baseline,c['bootstrap_seed']+i,c['bootstrap']))}
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'predictions.npz',item_id=ids,fold=fold,labels=y,**{k+'_binary':v for k,v in bins.items()},**{k+'_probability':v for k,v in rawfull.items()},**{k+'_quality_score':v for k,v in scores.items()},**saved);(out/'splits.json').write_text(json.dumps(splits,indent=2)+'\n');result={'status':'completed','pooled':pooled,'per_outer':records,'seconds':time.monotonic()-start,'source_sha256':{**c['input_sha256'],'runner':sha(__file__),'config':sha(a.config)},'model_sha256':{p.name:sha(p) for p in sorted(models.iterdir()) if p.is_file()},'protocol':'Outer-held strict. Outer-train is split before any fit into development and calibration. All base inner-OOF, meta and Platt fits use development only; final base heads fit development only and predict calibration plus held.','limitations':['New honest three-source downstream repeat, not historical seven-source reconstruction. Reused development folds are not an external test.']};(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
