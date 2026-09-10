"""Read-only CPU preflight for the two original Stack7-KD parents used by adapted refit."""
import hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
RUNNER=ROOT/'scripts/train_siglip_adapted_descriptor_refit_r01.py'
sp=importlib.util.spec_from_file_location('adapted_refit',RUNNER);M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M)
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.nested_seven_contract import validate_plan

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 cp=ROOT/'experiments/siglip/reports/20260910_kd_adapted_descriptor_refit_r01/config.json';c=json.loads(cp.read_text());started=time.monotonic()
 assert c['input_sha256'][str(RUNNER.relative_to(ROOT))]==sha(RUNNER)
 audit_cfg=M.validate_audit(c)
 plan=json.loads((ROOT/c['splits']).read_text());validate_plan(plan);outer=plan['outer_splits'][0];dev,cal,held=[list(map(str,outer[k])) for k in ('dev_ids','cal_ids','held_ids')]
 canonical=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist();assert canonical==plan['item_ids'] and list(map(len,(dev,cal,held)))==[3976,1985,3003] and len(set(dev+cal+held))==8964
 oldres=json.loads((ROOT/c['original_kd_results']).read_text());oldruns=json.loads((ROOT/c['old_runs']).read_text());assert oldres['training_runs']==oldruns and oldres['config_sha256']==c['old_config_sha256']
 with np.load(ROOT/c['old_predictions'],allow_pickle=False) as z:
  assert z['o0_item_id'].astype(str).tolist()==cal+held and z['pooled_item_id'].astype(str).tolist()==canonical
  assert all(z[f'o0_stack7_kd_seed{s}_{kind}'].shape==(4988,11) for s in (42,43) for kind in ('raw','binary'))
 records=[]
 for seed in (42,43):
  path=Path(c['parents'][str(seed)]);parent=torch.load(path,map_location='cpu',weights_only=False);rec=[r for r in oldruns if (r['outer'],r['seed'],r['arm'])==(0,seed,'stack7_kd')];assert len(rec)==1;rec=rec[0]
  M.validate_original_kd(rec,parent,path,dev,cal,held,seed,c)
  initp=Path(c['initial'][f'o0_seed{seed}']);init=torch.load(initp,map_location='cpu',weights_only=False)
  with torch.random.fork_rng(devices=[]):torch.manual_seed(seed);rebuilt=FrozenViewHeadV2(2304,766,width=256).state_dict()
  assert set(init)==set(rebuilt) and all(torch.equal(init[k],rebuilt[k]) for k in init)
  orderp=ROOT/c['orders'][f'o0_seed{seed}']
  with np.load(orderp,allow_pickle=False) as z:actual=[z[f'epoch{i}'].copy() for i in range(1,41)]
  expected=M.fixed_orders(seed,len(dev),40);assert all(np.array_equal(a,b) for a,b in zip(actual,expected))
  _,scale=M.prepare_geometry(ROOT/c['data_root'],dev,cal+held);assert M.same_scaler(scale,parent['geometry_preprocessing']) and scale['fit_ids_sha256']==parent['geometry_fit_ids_sha256']
  records.append({'seed':seed,'parent':str(path),'parent_sha256':sha(path),'old_run_checkpoint_sha256':rec['checkpoint_sha256'],'initial_sha256':sha(initp),'orders_sha256':sha(orderp),'orders_exact_40':True,'initial_state_exact':True,'scaler_exact_dev_only':True,'dev_rows':len(dev),'calibration_rows':len(cal),'held_rows':len(held)})
 out={'status':'passed','scope':'read-only CPU lineage/schema preflight; no fit, adapted cache replay, held metric, or CUDA','runner_sha256':sha(RUNNER),'config_sha256':sha(cp),'gpu_audit_results_sha256':sha(ROOT/c['gpu_independent_audit_results']),'gpu_audit_config_sha256':sha(ROOT/c['gpu_independent_audit_config']),'gpu_audit_bound_producer_results_sha256':audit_cfg['producer_results_sha256'],'old_results_sha256':sha(ROOT/c['original_kd_results']),'old_predictions_sha256':sha(ROOT/c['old_predictions']),'records':records,'elapsed_seconds':time.monotonic()-started,'limits':['Future adapted cache completion bindings are intentionally absent and were not checked.','No labels, model fit, cache replay, or GPU operation was performed.']}
 op=Path(__file__).with_name('PREFLIGHT_CPU_RESULT.json');op.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':'passed','result':str(op),'sha256':sha(op),'seconds':out['elapsed_seconds']}))
if __name__=='__main__':main()
