"""Independent checkpoint-to-submission audit; execute only after final binding."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.nested_seven_contract import ids_sha256
from src.tabular_pipeline import assemble, cleaned_geometry

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_ids(p):
    x=pd.read_csv(p,dtype={'item_id':str},usecols=['item_id']).item_id.astype(str).tolist(); assert x and len(x)==len(set(x)); return x
def views(cache,idfile,wanted):
    src=load_ids(idfile); loc=pd.Index(src).get_indexer(wanted); assert (loc>=0).all(); x=np.asarray(np.load(cache,mmap_mode='r')[loc],np.float32); assert x.shape==(len(wanted),6,2304) and np.isfinite(x).all(); return x
def geometry(data_root,ids,s):
    f,_,_=assemble(Path(data_root),'test'); f=cleaned_geometry(f).loc[ids,s['columns']].replace([np.inf,-np.inf],np.nan).astype(float)
    x=f.fillna(pd.Series(s['median'],index=s['columns'])).astype(np.float32).to_numpy(); x=np.clip((x-np.asarray(s['mean'],np.float32))/np.asarray(s['std'],np.float32),-10,10).astype(np.float32); assert x.shape==(len(ids),len(s['columns'])) and np.isfinite(x).all(); return x
def predict(m,v,g):
    m.eval(); out=[]
    with torch.inference_mode():
        for i in range(0,len(v),64): out.append(torch.sigmoid(m(torch.from_numpy(np.array(v[i:i+64],np.float32,copy=True)),torch.from_numpy(np.array(g[i:i+64],np.float32,copy=True)))).numpy())
    return np.concatenate(out).astype(np.float64)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); a=ap.parse_args(); spec=json.loads(a.config.read_text()); producer_cfg=ROOT/spec['producer_config']; c=json.loads(producer_cfg.read_text()); out=ROOT/c['output']; result=json.loads((out/'results.json').read_text()); audit_out=Path(__file__).with_name('results.json'); assert not audit_out.exists()
    for path,expected in spec['input_sha256'].items(): assert sha(ROOT/path)==expected,path
    assert sha(producer_cfg)==spec['producer_config_sha256'] and sha(out/'results.json')==spec['producer_results_sha256']; assert result['config_sha256']==sha(producer_cfg) and result['source_sha256']==c['input_sha256']['scripts/refit_stack7_kd_quality_r01.py']
    for path,expected in c['input_sha256'].items(): assert sha(ROOT/path)==expected,path
    ckpath=Path(result['checkpoint']); assert sha(ckpath)==result['checkpoint_sha256']==spec['checkpoint_sha256']; ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    ids=load_ids(ROOT/c['labels']); testids=load_ids(ROOT/c['test_ids']); assert ck['seed']==43 and ck['epochs']==40 and ck['updates']==5640 and ck['training_ids']==ids and ck['test_ids']==testids and ck['training_ids_sha256']==ids_sha256(ids) and ck['config_sha256']==sha(producer_cfg)
    assert ck['teacher_inputs_sha256']==result['teacher_sha256']==sha(out/'training_teacher.npz') and ck['initial_sha256']==result['initial_sha256']==sha(Path(c['models'])/'initial_seed43.pt') and ck['orders_sha256']==sha(out/'orders_seed43.npz')
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.manual_seed(43); fresh=FrozenViewHeadV2(2304,len(ck['geometry_preprocessing']['columns']),targets=11,width=256); initial=torch.load(Path(c['models'])/'initial_seed43.pt',map_location='cpu',weights_only=True); assert initial.keys()==fresh.state_dict().keys(); assert all(torch.equal(initial[k],fresh.state_dict()[k]) for k in initial)
    gen=torch.Generator().manual_seed(43)
    with np.load(out/'orders_seed43.npz',allow_pickle=False) as oz:
        assert oz.files==[f'epoch{i}' for i in range(1,41)]
        for i in range(1,41): assert np.array_equal(oz[f'epoch{i}'],torch.randperm(8964,generator=gen).numpy().astype(np.int32))
    v=views(ROOT/c['test_cache'],ROOT/c['test_ids'],testids); g=geometry(c['data_root'],testids,ck['geometry_preprocessing']); m=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256); m.load_state_dict(ck['model'],strict=True); replay=predict(m,v,g)
    with np.load(out/'test_outputs.npz',allow_pickle=False) as z:
        assert z['item_id'].astype(str).tolist()==testids and np.array_equal(replay,z['student_raw']) and np.array_equal(replay,z['student_replay_raw']); stack=np.asarray(z['stack7_raw'],np.float64); mixed=.8*stack+.2*replay; assert np.array_equal(mixed,z['mixed_quality_side']); baseline=np.asarray(z['baseline_binary'],np.int8); final=np.asarray(z['final_binary'],np.int8)
    oldcsv=pd.read_csv(ROOT/c['baseline_csv'],dtype={'item_id':str}); assert oldcsv.item_id.tolist()==testids and oldcsv.columns.tolist()==['item_id',*SUBMISSION_COLUMNS] and np.isin(oldcsv[SUBMISSION_COLUMNS].to_numpy(),[0,1]).all() and np.array_equal(oldcsv[SUBMISSION_COLUMNS].to_numpy(),baseline)
    with np.load(ROOT/c['stack_test'],allow_pickle=False) as original:
        assert original['test_item_id'].astype(str).tolist()==testids and np.array_equal(original['test_raw'],stack) and np.array_equal(original['test_binary'],baseline)
    deploy=np.load(out/'deployment_calibration_inputs.npz',allow_pickle=False); assert deploy['item_id'].astype(str).tolist()==ids; assert np.array_equal(deploy['mixed_quality_side'],.8*deploy['stack_crossfit']+.2*deploy['student_oof'])
    with np.load(ROOT/c['meta_crossfit'],allow_pickle=False) as cross:
        assert cross['item_id'].astype(str).tolist()==ids and np.array_equal(cross['crossfit_raw'],deploy['stack_crossfit'])
    with np.load(ROOT/c['kd_oof'],allow_pickle=False) as kd:
        assert kd['pooled_item_id'].astype(str).tolist()==ids and np.array_equal(kd['pooled_oof_stack7_kd_seed43_raw'],deploy['student_oof'])
    y=pd.read_csv(ROOT/c['labels'],dtype={'item_id':str}).set_index('item_id').loc[ids,TARGET_COLUMNS].to_numpy(np.int8); recipe_doc=json.loads((out/'quality_recipe.json').read_text()); recipe=recipe_doc['calibration']; assert fit_block_calibration_v2(y,deploy['mixed_quality_side'],deploy['stack_crossfit'][:,:10])==recipe
    expected=baseline.copy(); expected[:,-1]=apply_block_calibration_v2(mixed,stack[:,:10],recipe)[:,-1]; assert np.array_equal(expected,final) and np.array_equal(final[:,:10],baseline[:,:10])
    csv=pd.read_csv(out/'submission.csv',dtype={'item_id':str}); assert csv.item_id.tolist()==testids and np.array_equal(csv[SUBMISSION_COLUMNS].to_numpy(np.int8),final) and sha(out/'submission.csv')==result['submission_sha256']
    payload={'status':'passed','audit_source_sha256':sha(__file__),'producer_source_sha256':result['source_sha256'],'producer_config_sha256':sha(producer_cfg),'producer_results_sha256':sha(out/'results.json'),'checkpoint_sha256':sha(ckpath),'checks':{'checkpoint_identity':True,'fresh_initial_exact':True,'all_40_orders_exact':True,'test_preprocessing_rows':669,'checkpoint_forward_exact':True,'deployment_mix_and_recipe_exact':True,'final_binary_and_csv_exact':True,'defect_changed_cells':int(np.count_nonzero(final[:,:10]!=baseline[:,:10])),'quality_changed_cells':int(np.count_nonzero(final[:,-1]!=baseline[:,-1]))}}
    audit_out.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps(payload))
if __name__=='__main__': main()
