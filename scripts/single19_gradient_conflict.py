"""Read-only checkpoint gradient audit on original training rows; no optimizer steps."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead,metric_label_weights
from src.tabular_pipeline import assemble,cleaned_geometry

def vector(grads):return torch.cat([g.reshape(-1) for g in grads])
def stats(q,d):
 dot=float(q@d);qn=float(q@q);dn=float(d@d)
 return {'cosine':dot/max((qn*dn)**.5,1e-30),'dot':dot,'quality_norm':qn**.5,'defect_norm':dn**.5,'quality_directional_derivative_joint':-qn-dot,'defect_directional_derivative_joint':-dn-dot,'defect_step_harms_quality':dot<0,'joint_step_harms_quality':qn+dot<0,'joint_step_harms_defect':dn+dot<0}
def main():
 torch.set_num_threads(2);start=time.monotonic();path=Path('models_siglip2_bce_fold1_v1/fold_1.pt');sha=hashlib.sha256(path.read_bytes()).hexdigest();c=torch.load(path,map_location='cpu',weights_only=False);assert c['fold']==1
 model=FrozenViewHead(c['image_dim'],c['geometry_dim']);model.load_state_dict(c['model'],strict=True)
 labels=pd.read_csv('data/AIC_data/train.csv').set_index('item_id');folds=pd.read_csv('models/folds.csv').set_index('item_id');train_ids=labels.index[folds.loc[labels.index,'fold']!=1];yt=torch.tensor(labels.loc[train_ids,TARGET_COLUMNS].to_numpy(np.float32));positive=yt.sum(0);pw=((len(yt)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6);lw=metric_label_weights(yt)
 ids=np.array(train_ids)[np.random.default_rng(20260906).permutation(len(train_ids))[:1024]];assert (folds.loc[ids,'fold']!=1).all()
 cached_ids=pd.read_csv('data/siglip2_so400m384/train_ids.csv').item_id;ix=pd.Index(cached_ids).get_indexer(ids);assert (ix>=0).all();x=np.array(np.load('data/siglip2_so400m384/train.npy',mmap_mode='r')[ix],dtype=np.float32);y=torch.tensor(labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32))
 frame,_,_=assemble(Path('data/AIC_data'),'train');raw=cleaned_geometry(frame).loc[ids,c['stat_columns']].to_numpy(np.float32);raw=np.where(np.isnan(raw),c['stat_median'],raw).astype(np.float32);g=np.clip((raw-c['stat_mean'])/c['stat_std'],-10,10);assert np.isfinite(x).all() and np.isfinite(g).all()
 shared=[(n,p) for n,p in model.named_parameters() if n.startswith(('project.','geometry.','global_head.0.','global_head.2.'))];params=[p for n,p in shared];rows=[]
 for mode in ['eval','train_dropout']:
  model.train(mode=='train_dropout')
  for batch in range(16):
   torch.manual_seed(9000+batch);sl=slice(batch*64,(batch+1)*64);logits=model(torch.from_numpy(x[sl]),torch.from_numpy(g[sl]));el=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[sl],pos_weight=pw,reduction='none').mean(0)
   for objective,w in [('bce',torch.ones(11)/11),('metric_bce',lw)]:
    q=torch.autograd.grad(el[-1]*w[-1],params,retain_graph=True);d=torch.autograd.grad((el[:-1]*w[:-1]).sum(),params,retain_graph=True);qv,dv=vector(q),vector(d);s=stats(qv,dv)
    groups={prefix:stats(vector([a for (n,_),a in zip(shared,q) if n.startswith(prefix)]),vector([a for (n,_),a in zip(shared,d) if n.startswith(prefix)])) for prefix in ['project.','geometry.','global_head.']}
    rows.append({'mode':mode,'objective':objective,'batch':batch,'quality_positive':int(y[sl,-1].sum()),**s,'groups':groups})
  print('DONE',mode,flush=True)
 summary={}
 for mode in ['eval','train_dropout']:
  for objective in ['bce','metric_bce']:
   rr=[r for r in rows if r['mode']==mode and r['objective']==objective];summary[mode+'/'+objective]={'batches':len(rr),'mean_cosine':float(np.mean([r['cosine'] for r in rr])),'negative_cosine_fraction':float(np.mean([r['cosine']<0 for r in rr])),'joint_harms_quality_fraction':float(np.mean([r['joint_step_harms_quality'] for r in rr])),'joint_harms_defect_fraction':float(np.mean([r['joint_step_harms_defect'] for r in rr])),'median_quality_to_defect_norm':float(np.median([r['quality_norm']/r['defect_norm'] for r in rr])),'group_negative_cosine_fraction':{k:float(np.mean([r['groups'][k]['cosine']<0 for r in rr])) for k in ['project.','geometry.','global_head.']}}
 assert all(torch.equal(model.state_dict()[k],v) for k,v in c['model'].items());assert sha==hashlib.sha256(path.read_bytes()).hexdigest()
 out=Path('reports/single19_gradient_conflict');out.mkdir(exist_ok=False);report={'checkpoint':str(path),'checkpoint_sha256':sha,'checkpoint_loss':'BCE40epochs; trainedfold0+2','rows':len(ids),'train_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'audit_fold_counts':folds.loc[ids,'fold'].value_counts().to_dict(),'ids':ids.tolist(),'shared_parameters':[n for n,p in shared],'summary':summary,'batches':rows,'optimizer_steps':0,'state_bit_exact_unchanged':True,'gpu':False,'seconds':time.monotonic()-start,'limitations':['Single selected trained frozen-head state, not full fine-tuned encoder or optimization trajectory','Gradient conflict is a local first-order observation; it does not establish held-out negative transfer or a benefit from PCGrad','Training rows only; no calibration/screen/test labels used for this diagnostic']};(out/'audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
