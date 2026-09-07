"""Diagnostic only: compare fixed 3D-PAQA inputs and outputs across fresh processes."""
import argparse,json,subprocess,sys,hashlib,random
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_3d_paqa_runtime import load_model,seed_all,infer_one,sha
from src.paqa_features import prepare_paqa_input

def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def child(cfg,name,pattern):
 out=Path(cfg['output']);torch.set_num_threads(2);seed_all(cfg['seed']);model=load_model(cfg)
 import spconv.constants as constants
 flags={'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'spconv':{k:str(getattr(constants,k)) for k in dir(constants) if 'TF32' in k or 'ALGO' in k}}
 index={p.stem:p for p in Path(cfg['mesh_root']).rglob('*.npz')};rows=[];es=[];ps=[]
 for item in cfg['sample_ids']:
  d=prepare_paqa_input(index[item],item,n_points=cfg['sample_points'],base_seed=cfg['seed']);data={'coord':d.coord,'grid_coord':d.grid_coord,'feat':d.feat};hashes={k:digest(v) for k,v in data.items()};seed_all(cfg['seed']);e,p=infer_one(model,data);repeat=None
  if pattern=='two':seed_all(cfg['seed']);e2,p2=infer_one(model,data);repeat={'embedding':float(abs(e-e2).max()),'scores':float(abs(p-p2).max())}
  rows.append({'item_id':item,'input_hashes':hashes,'shape':{k:list(v.shape) for k,v in data.items()},'repeat':repeat});es.append(e);ps.append(p)
 np.savez_compressed(out/(name+'.npz'),embedding=es,scores=ps,item_id=cfg['sample_ids']);(out/(name+'.json')).write_text(json.dumps({'pattern':pattern,'flags':flags,'rows':rows},indent=2)+'\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--child');ap.add_argument('--pattern',choices=['one','two']);a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
 if a.child:child(cfg,a.child,a.pattern);return
 names=['one_a','two_a','one_b','two_b']
 for name in names:
  with (out/(name+'.log')).open('w') as log:subprocess.run([sys.executable,__file__,'--config',a.config,'--child',name,'--pattern',name.split('_')[0]],check=True,stdout=log,stderr=subprocess.STDOUT)
 arrays={n:np.load(out/(n+'.npz')) for n in names};metadata={n:json.loads((out/(n+'.json')).read_text()) for n in names};reference=np.load(cfg['reference']);input_exact=all(metadata[n]['rows'][i]['input_hashes']==metadata[names[0]]['rows'][i]['input_hashes'] for n in names for i in range(16));comparisons={}
 for n,z in arrays.items():
  comparisons[n]={'vs_resource':{k:float(abs(z[k]-reference[k]).max()) for k in ['embedding','scores']},'per_id_vs_resource':[{'item_id':cfg['sample_ids'][i],**{k:float(abs(z[k][i]-reference[k][i]).max()) for k in ['embedding','scores']}} for i in range(16)]}
 pairwise={a+'__'+b:{k:float(abs(arrays[a][k]-arrays[b][k]).max()) for k in ['embedding','scores']} for i,a in enumerate(names) for b in names[i+1:]}
 r={'status':'diagnostic_completed','input_hashes_crossprocess_exact':input_exact,'comparisons':comparisons,'pairwise':pairwise,'flags':metadata[names[0]]['flags'],'source_sha256':sha(__file__),'config_sha256':sha(a.config),'note':'No tolerance or production recipe changed; this is localization, not a passed feature gate.'};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':main()
