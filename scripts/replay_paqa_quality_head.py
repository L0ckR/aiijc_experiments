"""Reconstruct a fixed PAQA LR head and gate against saved known-screen outputs."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.block_calibration import fit_block_calibration,apply_block_calibration

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);assert not (out/'replay.json').exists();started=time.monotonic()
 for path,h in c['source_hashes'].items():assert sha(path)==h,path
 m=json.loads(Path(c['manifest']).read_text());ids=sum([m['parts'][k]['ids'] for k in ['train','calibration','screen']],[]);assert len(ids)==3074 and len(set(ids))==3074
 z=np.load(c['cache']);assert z['item_id'].tolist()==ids;x=np.column_stack([z['embedding'],z['scores']]);assert x.shape==(3074,518) and np.isfinite(x).all()
 y=pd.read_csv(c['labels']).set_index('item_id').loc[ids[:2053],TARGET_COLUMNS].to_numpy(np.int8)
 scaler=StandardScaler().fit(x[:1553]);xx=scaler.transform(x);models=[];p=np.empty((3074,11),np.float32)
 for j in range(11):
  model=LogisticRegression(C=.1,class_weight='balanced',solver='liblinear',max_iter=1000,random_state=42);model.fit(xx[:1553],y[:1553,j]);p[:,j]=model.predict_proba(xx)[:,1];models.append(model)
 old=np.load(c['reference_predictions']);assert old['item_id'].tolist()==ids[2053:];delta=float(abs(p[2053:]-old['paqa518_lr_probability']).max());assert delta<=c['atol'],delta
 records=json.loads(Path(c['reference_results']).read_text())['records'];standalone=next(r for r in records if r['arm']=='paqa518_lr');recipe=fit_block_calibration(y[1553:],p[1553:2053],p[1553:2053,:10]);assert recipe==standalone['calibration'];b=apply_block_calibration(p[2053:],p[2053:,:10],recipe);assert np.array_equal(b,old['paqa518_lr_binary'])
 matched={}
 for seed,path in c['baseline'].items():
  bp=np.load(path)['probabilities'];assert bp.shape==(3074,11);mix=.9*bp+.1*p;arm='sig90_paqa518_lr10_quality_only';r=next(r for r in records if r['seed']==int(seed) and r['arm']==arm)
  reproduced=fit_block_calibration(y[1553:],mix[1553:2053],bp[1553:2053,:10]);assert reproduced==r['calibration'];binary=apply_block_calibration(mix[2053:],bp[2053:,:10],r['calibration']);assert np.array_equal(binary,old[f'{arm}_seed{seed}_binary']);assert np.array_equal(binary[:,:10],old[f'baseline_seed{seed}'][:,:10]);matched[seed]={'binary_exact':True,'calibration_exact':True,'calibration':r['calibration']}
 joblib.dump({'scaler':scaler,'models':models,'columns':TARGET_COLUMNS,'standalone_calibration':recipe,'quality_blend_calibration':matched,'feature_order':'embedding512_then_scores6','sklearn_version':sklearn.__version__},out/'head.joblib')
 np.savez_compressed(out/'probabilities.npz',item_id=ids,probabilities=p)
 result={'status':'PASS','rows':3074,'raw_reference_rows':1021,'raw_max_abs':delta,'standalone_binary_exact':True,'standalone_calibration_exact':True,'matched_quality_blends':matched,'new_held_labels_read':False,'seconds':time.monotonic()-started,'source_hashes':c['source_hashes'],'runner_sha256':sha(__file__),'config_sha256':sha(a.config),'sklearn_version':sklearn.__version__,'artifacts':{str(out/f):sha(out/f) for f in ['head.joblib','probabilities.npz']}}
 (out/'replay.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if '--config' in sys.argv:
   c=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text());out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);(out/'failure.json').write_text(json.dumps({'status':'failed','error':str(e),'type':type(e).__name__},indent=2)+'\n')
  traceback.print_exc();sys.exit(1)
