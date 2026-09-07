import numpy as np,json,pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score,roc_auc_score
root=Path('.');p=root/'experiments/geometry/reports/20260907_surface_boundary_features_r01';z=np.load(p/'features.npz',allow_pickle=False);m=json.loads((root/'experiments/siglip/reports/siglip_quality_rank_control/manifest.json').read_text());ids=sum((m['parts'][x]['ids'] for x in ('train','calibration','screen')),[]);assert z['item_id'].astype(str).tolist()==ids
x=z['features'][:1553];names=z['names'].astype(str).tolist();y=pd.read_csv(root/'data/AIC_data/train.csv',dtype={'item_id':str}).set_index('item_id').loc[ids[:1553]];targets=['OUTPUT:open','OUTPUT:partial','OUTPUT:artifacts','OUTPUT:intersection','OUTPUT:noisy','OUTPUT:quality'];import sklearn
out={'rows':1553,'scope':'train only descriptive; no held labels','sklearn_version':sklearn.__version__,'manifest_sha256':__import__('hashlib').sha256((root/'experiments/siglip/reports/siglip_quality_rank_control/manifest.json').read_bytes()).hexdigest(),'surface_cache_sha256':__import__('hashlib').sha256((p/'features.npz').read_bytes()).hexdigest(),'label_order':targets,'ids_sha256':__import__('hashlib').sha256('\n'.join(ids[:1553]).encode()).hexdigest(),'targets':{}}
for t in targets:
 a=[];yy=y[t].to_numpy()
 for j,n in enumerate(names):
  v=x[:,j]; ap=average_precision_score(yy,v) if np.unique(v).size>1 else float(yy.mean());auc=roc_auc_score(yy,v) if np.unique(v).size>1 else .5
  a.append({'feature':n,'ap':float(ap),'ap_negated':float(average_precision_score(yy,-v) if np.unique(v).size>1 else yy.mean()),'auc':float(auc),'zero_fraction':float((v==0).mean()),'q':[float(q) for q in np.quantile(v,[0,.25,.5,.75,.9,.99,1])]})
 out['targets'][t]={'support':int(yy.sum()),'top_ap':sorted(a,key=lambda q:max(q['ap'],q['ap_negated']),reverse=True)[:8],'features':a}
(p/'train_associations.json').write_text(json.dumps(out,indent=2)+'\n')
lines=['# Surface-boundary train associations','','Fixed manifest train subset: 1,553 rows only. These are descriptive univariate associations; they are not causal CFD evidence, model selection, or held-screen validation. AP is shown for both increasing and decreasing directions, so a relation where fewer boundaries corresponds to good quality is visible.','']
for t,v in out['targets'].items():
 lines+=['## '+t+f" (support {v['support']})",'','| feature | AP(increasing/decreasing) | AUC | zero fraction |','|---|---:|---:|---:|']
 for q in v['top_ap'][:5]:lines.append(f"| {q['feature']} | {q['ap']:.3f}/{q['ap_negated']:.3f} | {q['auc']:.3f} | {q['zero_fraction']:.3f} |")
 lines.append('')
lines+=['Raw and welded blocks measure the same topology before/after exact coordinate welding; divergence therefore flags duplicate-coordinate indexing sensitivity. Several count/fraction columns are controls already partly covered by g766. The additional loop length, span, diameter and area-weighted shell summaries describe surface boundaries, not volume-cell CFD quantities such as non-orthogonality or Jacobians.']
out['source_sha256']=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()
(p/'DATA_ASSOCIATIONS.md').write_text('\n'.join(lines)+'\n')
