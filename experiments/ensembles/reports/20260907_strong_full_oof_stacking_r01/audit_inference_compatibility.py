import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,pandas as pd
from src.config import TARGET_COLUMNS
P=Path(__file__).resolve().parent
sources=['outputs/full_refit/siglip/result/probabilities.csv','outputs/full_refit/dino/result/probabilities.csv','experiments/tabular/models/models_stat_v1/full_train/probabilities.csv']
manifests=['outputs/full_refit/siglip/result/complete.json','outputs/full_refit/dino/result/complete.json','experiments/tabular/models/models_stat_v1/full_train/manifest.json']
reference=pd.read_csv('data/test.csv',usecols=['item_id']).item_id.to_numpy(str);assert len(reference)==len(set(reference))==669
rows=[];canonical=['p_'+c for c in TARGET_COLUMNS]
for name,path,manifest in zip(['siglip','dino','stat'],sources,manifests):
 d=pd.read_csv(path,dtype={'item_id':str});assert len(d)==669 and d.item_id.is_unique and set(d.item_id)==set(reference);assert d.columns.tolist()==['item_id']+canonical;values=d[canonical].to_numpy();assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all();meta=json.loads(Path(manifest).read_text());config=meta.get('config',meta)
 rows.append({'name':name,'probabilities':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'manifest':manifest,'manifest_sha256':hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),'rows':669,'target_columns':canonical,'ids_same_order_as_test':bool(np.array_equal(d.item_id.to_numpy(),reference)),'finite_unit_interval':True,'training_protocol':{k:config[k] for k in ['seed','head_epochs','head_schedule_epochs','fine_epochs','fine_schedule_epochs','unfreeze_blocks','iterations','training_rows'] if k in config}})
r={'status':'SCHEMA_GO_SIGLIP_FINE_EPOCH_HETEROGENEITY','component_order':['siglip','dino','stat'],'components':rows,'test_ids_source':'data/test.csv','test_ids_sha256':hashlib.sha256('\n'.join(reference).encode()).hexdigest(),'selected_epoch_audit':str(P/'selected_epoch_audit.json'),'source_epoch_mismatch':['All SigLIP/DINO OOF heads selected epoch3 from40; matches full-refit head3 and40 schedule. No head epoch mismatch.','DINO fine selected3/3/3, matching full-refit fine3. SigLIP fine selected1/2/2; full-refit fine1 matchesfold0, differsfolds1/2 only.','Stat manifest800 iterations seed42 full8964; complete OOF training-recipe equivalence not audited here.'],'decision':'Schema GO. No blanket budget mismatch: exact selected epochs verified in selected_epoch_audit.json. Exploratory refit may use existing test outputs with explicit SigLIP fine-tune epoch heterogeneity; no independent matched-protocol performance claim.','limits':['Probability marginal shifts on trainOOF versus test are confounded with test population and cannot alone diagnose calibration error.','OOF own-fold checkpoint/global feature selection already limit pristine heldout evidence.'],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(P/'inference_compatibility.json').write_text(json.dumps(r,indent=2)+'\n');print([(x['name'],x['rows'],x['ids_same_order_as_test'],x['training_protocol']) for x in rows])
