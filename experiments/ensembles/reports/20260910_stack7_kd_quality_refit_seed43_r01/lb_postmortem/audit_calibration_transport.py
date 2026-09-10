"""Same-ID audit of saved prediction families and frozen quality recipes; no fitting."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from src.metrics import enforce_quality_consistency
P=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def quality(raw,recipes,fold):
 b=np.empty(len(raw),np.int8)
 for o in range(3):
  take=fold==o;r=recipes[o];q=enforce_quality_consistency(raw[take],r['alpha'],r['rule'])[:,-1];b[take]=(q>=r['threshold']).astype(np.int8)
 return b

def main():
 c=read(P/'transport_config.json')
 for p,h in c['input_sha256'].items():assert sha(ROOT/p)==h
 dest=P/'transport_results.json';assert not dest.exists();n=ROOT/'experiments/ensembles/reports/20260908_nested_seven_producers_r02';q=ROOT/'experiments/ensembles/reports/20260910_stack7_kd_quality_nested_r01';s=ROOT/'experiments/siglip/reports/20260910_nested_stack7_distill_r01';prod=ROOT/'experiments/ensembles/reports/20260909_stack7_full_refit_r01'
 nz=np.load(n/'evaluation/predictions.npz',allow_pickle=False);pz=np.load(prod/'meta_fit/predictions.npz',allow_pickle=False);kz=np.load(s/'output/predictions.npz',allow_pickle=False);ids=nz['item_id'].astype(str);assert len(ids)==len(set(ids))==8964;assert np.array_equal(ids,pz['item_id'].astype(str));assert np.array_equal(ids,kz['pooled_item_id'].astype(str));fold=nz['outer_fold'];assert np.array_equal(fold,pz['outer_fold']);assert np.array_equal(fold,kz['pooled_outer_fold'])
 nr=np.asarray(nz['stack7_probability'],np.float64);pr=np.asarray(pz['crossfit_raw'],np.float64);kd=np.asarray(kz['pooled_oof_stack7_kd_seed43_raw'],np.float64)
 for x in [nr,pr,kd]:assert x.shape==(8964,11) and np.isfinite(x).all() and (x>=0).all() and (x<=1).all()
 nested_old=[next(x['recipe']['quality'] for x in read(n/'evaluation/results.json')['per_outer'] if x['outer']==o and x['method']=='stack7') for o in range(3)];nested_new=[read(q/'output/recipes.json')[f'o{o}_seed43']['quality'] for o in range(3)];deploy_old=read(prod/'export_metadata.json')['calibration']['quality'];deploy_new=read(P.parent/'output/quality_recipe.json')['calibration']['quality']
 recipes={'nested_baseline':nested_old,'nested_kd43':nested_new,'deploy_baseline':[deploy_old]*3,'deploy_kd43':[deploy_new]*3};raws={'nested_stack':nr,'deploy_stack':pr,'nested_mix':.8*nr+.2*kd,'deploy_mix':.8*pr+.2*kd};bits={a+'__'+b:quality(raw,r,fold) for a,raw in raws.items() for b,r in recipes.items()}
 assert np.array_equal(bits['nested_stack__nested_baseline'],nz['stack7_binary'][:,-1]);assert np.array_equal(bits['deploy_stack__deploy_baseline'],pz['crossfit_binary'][:,-1])
 with np.load(q/'output/binaries_before_held.npz',allow_pickle=False) as z:assert np.array_equal(z['seed43'][:,-1],bits['nested_mix__nested_kd43'])
 reference=bits['nested_stack__nested_baseline'];matrix={}
 for name,b in bits.items():matrix[name]={'good':int(b.sum()),'changed_vs_nested_baseline':int((b!=reference).sum()),'low_to_good_vs_nested':int(((b==1)&(reference==0)).sum()),'good_to_low_vs_nested':int(((b==0)&(reference==1)).sum()),'good_per_outer':[int(b[fold==o].sum()) for o in range(3)]}
 dif=abs(pr-nr);result={'status':'completed','rows':8964,'same_ids_and_fold_exact':True,'KD_raw_held_fixed_across_all_comparisons':True,'matrix':matrix,'stack_raw_difference':{'quality_mae':float(dif[:,-1].mean()),'quality_maxabs':float(dif[:,-1].max()),'all11_mae':float(dif.mean()),'changed_raw_quality_rows':int((dif[:,-1]>0).sum())},'recipes':recipes,'config_sha256':sha(P/'transport_config.json'),'source_sha256':sha(__file__),'limitations':['No new score computed. Deployment recipes used these8964 labels for calibration, so crossing them onto the same rows is not independent validation.','Raw family changes trained meta state and its training context; it is not a permutation or threshold-only bug.','The direction of good-count change is descriptive, not evidence of which answers are correct.']};dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'completed','matrix_good':{k:v['good'] for k,v in matrix.items()},'raw_diff':result['stack_raw_difference']}))
if __name__=='__main__':main()
