"""Read-only CPU preflight for the registered Stack7-KD metric-allocation run."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from scripts.train_nested_stack7_kd_metric_allocation_r01 import metric_allocation,prepare_geometry,same_scaler,sha,validate,validate_historical_reference,fixed_orders
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.nested_seven_contract import validate_plan

def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 cp=ROOT/'experiments/siglip/reports/20260910_nested_stack7_kd_metric_allocation_r01/config.json';cfg=json.loads(cp.read_text());started=time.monotonic();validate(cfg,Path(cfg['config_path']))
 assert digest(ROOT/'scripts/train_nested_stack7_kd_metric_allocation_r01.py')==cfg['input_sha256']['scripts/train_nested_stack7_kd_metric_allocation_r01.py'];assert len(TARGET_COLUMNS)==11 and TARGET_COLUMNS[10]=='OUTPUT:quality'
 plan=json.loads((ROOT/cfg['splits']).read_text());validate_plan(plan);canonical=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist();assert canonical==plan['item_ids'] and len(set(canonical))==8964
 oldruns=json.loads((ROOT/cfg['old_runs']).read_text());oldres=json.loads((ROOT/cfg['old_results']).read_text());assert oldres['training_runs']==oldruns and len(oldruns)==12
 with np.load(ROOT/cfg['old_teacher'],allow_pickle=False) as tz,np.load(ROOT/cfg['old_predictions'],allow_pickle=False) as pz:
  assert pz['pooled_item_id'].astype(str).tolist()==canonical;records=[]
  for outer in plan['outer_splits']:
   o=int(outer['outer']);dev,cal,held=[list(map(str,outer[k])) for k in ('dev_ids','cal_ids','held_ids')];assert pz[f'o{o}_item_id'].astype(str).tolist()==cal+held and tz[f'o{o}_item_id'].astype(str).tolist()==dev;t2=tz[f'o{o}_teacher_target_t2'];labels=pd.read_csv(ROOT/cfg['labels'],dtype={'item_id':str}).set_index('item_id').loc[dev,TARGET_COLUMNS].to_numpy();w,summary=metric_allocation(labels,t2);assert w.shape==(11,) and w.dtype==np.float32 and w[10]==np.float32(.5) and np.isclose(w[:10].sum(),.5) and summary['quality_weight']==.5
   assert all(pz[f'o{o}_stack7_kd_seed{s}_{kind}'].shape==(len(cal)+len(held),11) for s in (42,43) for kind in ('raw','binary'))
   g,sc=prepare_geometry(ROOT/cfg['data_root'],dev,cal+held);assert g.shape==(len(dev)+len(cal)+len(held),766) and np.isfinite(g).all()
   for seed in (42,43):
    tag=f'o{o}_seed{seed}';ckp=Path(cfg['old_geometry_checkpoint'][tag]);ck=torch.load(ckp,map_location='cpu',weights_only=False);matches=[r for r in oldruns if (r['outer'],r['seed'],r['arm'])==(o,seed,'stack7_kd')];assert len(matches)==1;validate_historical_reference(matches[0],ck,ckp,Path(cfg['old_initial'][tag]),Path(cfg['old_orders'][tag]),cfg['old_geometry_checkpoint_sha256'][tag],dev,cal,held,seed,cfg['old_config_sha256'],cfg['input_sha256'][cfg['old_teacher']]);assert same_scaler(sc,ck['geometry_preprocessing'])
    init=torch.load(cfg['old_initial'][tag],map_location='cpu',weights_only=False)
    with torch.random.fork_rng(devices=[]):torch.manual_seed(seed);rebuilt=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256).state_dict()
    assert set(init)==set(rebuilt) and all(torch.equal(init[k],rebuilt[k]) for k in init)
    with np.load(cfg['old_orders'][tag],allow_pickle=False) as oz:actual=[oz[f'epoch{i}'] for i in range(1,41)]
    assert all(np.array_equal(a,b) for a,b in zip(actual,fixed_orders(seed,len(dev),40)))
    records.append({'outer':o,'seed':seed,'checkpoint_sha256':digest(ckp),'arm':ck['arm'],'dev_rows':len(dev),'calibration_rows':len(cal),'held_rows':len(held),'scaler_exact':True,'init_exact':True,'orders40_exact':True,'quality_column_index':10,'quality_column':TARGET_COLUMNS[10],'quality_weight':float(w[10]),'defect_weight_sum':float(w[:10].sum())})
 result={'status':'passed','scope':'registered read-only CPU input preflight; no fit, estimator, held metric, or GPU','source_sha256':digest(ROOT/'scripts/train_nested_stack7_kd_metric_allocation_r01.py'),'config_sha256':digest(cp),'exact_input_pin_count':len(cfg['input_sha256']),'target_columns':list(TARGET_COLUMNS),'quality_index':10,'records':records,'elapsed_seconds':time.monotonic()-started,'limitations':['This verifies inputs and proposed computation only; no outcome is known.','Outer folds are reused development data.']};out=Path(__file__).with_name('PREFLIGHT_RESULT.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'passed','result_sha256':digest(out),'seconds':result['elapsed_seconds']}))
if __name__=='__main__':main()
