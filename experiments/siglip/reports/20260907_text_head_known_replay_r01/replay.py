"""Known-ID text-head replay only; no label arrays are accessed."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path.cwd()))
from src.frozen_view_head import FrozenViewHead
from src.metrics import enforce_quality_consistency
p=Path(__file__).parent;c=json.loads((p/'config.json').read_text())
if (p/'results.json').exists():raise FileExistsError('Freshresultrequired')
torch.set_num_threads(2)
m=json.loads(Path(c['manifest']).read_text());ids=np.asarray(sum([m['parts'][k]['ids'] for k in ['train','calibration','screen']],[]));assert len(ids)==3074
geom=np.load(c['geometry']);ix=pd.Index(geom['item_id'].astype(str)).get_indexer(ids);assert ix.min()>=0;g=geom['g'][ix].astype(np.float32)
ci=pd.read_csv(Path(c['image_cache'])/'train_ids.csv',dtype={'item_id':str}).item_id;vi=pd.Index(ci).get_indexer(ids);assert ci.is_unique and vi.min()>=0;v=np.array(np.load(Path(c['image_cache'])/'train.npy',mmap_mode='r')[vi],np.float32)
t=np.load(Path(c['aux_cache'])/'text.npy');pool=v[:,:,:1152].copy();pool/=np.maximum(np.linalg.norm(pool,axis=-1,keepdims=True),1e-12);semantic=np.einsum('nvd,kd->nvk',pool,t).astype(np.float32)
ai=pd.read_csv(Path(c['aux_cache'])/'ids.csv',dtype={'item_id':str}).item_id;ax=pd.Index(ai).get_indexer(ids);assert ai.is_unique and ax.min()>=0;old=np.load(Path(c['aux_cache'])/'semantic.npy')[ax];err=float(np.max(np.abs(old-semantic)));assert err<=1e-6
fit=old[:1553].reshape(1553,264);mean=fit.mean(0,dtype=np.float64).astype(np.float32);std=np.maximum(fit.std(0,dtype=np.float64).astype(np.float32),1e-6);gg=np.concatenate([g,(semantic.reshape(3074,264)-mean)/std],1).astype(np.float32)
sources=[__file__,str(p/'config.json'),c['manifest'],c['geometry'],'src/frozen_view_head.py','src/metrics.py',str(Path(c['image_cache'])/'train.npy'),str(Path(c['aux_cache'])/'semantic.npy'),str(Path(c['aux_cache'])/'text.npy')]+list(c['heads'].values())+list(c['references'].values());hashes={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in sources};rows=[];stored={}
for seed in [42,43]:
 model=FrozenViewHead(2304,1030);model.load_state_dict(torch.load(c['heads'][str(seed)],map_location='cpu',weights_only=False)['model']);model.eval()
 with torch.inference_mode():pred=np.concatenate([model(torch.from_numpy(v[i:i+64]),torch.from_numpy(gg[i:i+64])).sigmoid().numpy() for i in range(0,3074,64)])
 ref=np.load(c['references'][str(seed)]);assert ref['ids'].astype(str).tolist()==ids[1553:].tolist();delta=float(np.abs(pred[1553:]-ref['probabilities']).max());assert delta<=1e-6
 binary=enforce_quality_consistency(pred[1553:],float(ref['alpha']),str(ref['rule']))>=ref['thresholds'];expected=enforce_quality_consistency(ref['probabilities'],float(ref['alpha']),str(ref['rule']))>=ref['thresholds'];exact=np.array_equal(binary,expected) and np.array_equal(binary[500:],ref['screen_binary']);assert exact
 rows.append({'seed':seed,'max_probability_abs':delta,'binary_exact_cal_and_screen':exact});stored[f'p_seed{seed}']=pred
assert hashes=={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in sources}
np.savez_compressed(p/'known_predictions.npz',item_id=ids,**stored)
r={'status':'passed','semantic_max_abs':err,'rows':rows,'known_feature_rows':3074,'known_prediction_reference_rows':1521,'labels_read':False,'unseen_rows_inferred':0,'scaler_fit_rows':1553,'source_sha256':hashes};(p/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='source_sha256'}))
