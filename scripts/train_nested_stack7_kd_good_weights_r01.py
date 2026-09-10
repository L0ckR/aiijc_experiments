"""Teacher-informed hard-good weighting control for the completed nested KD run.

Only the hard-BCE quality element is reweighted using saved T=2 outer-dev teacher confidence. Soft KD and all defect hard-BCE elements remain unchanged.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256, validate_plan
from scripts.train_nested_stack7_distill_r01 import cache_rows, prepare_geometry, predict, metrics, read_labels, sha, write_json, soft_bernoulli_cross_entropy


def hard_good_weights(labels: np.ndarray, teacher_t2: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fixed within-positive quality hard-BCE redistribution, no defect/soft weight."""
    raw=np.asarray(labels)
    t=np.asarray(teacher_t2,dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 11 or raw.shape != t.shape or not np.isin(raw,[0,1]).all() or not np.isfinite(t).all() or (t<0).any() or (t>1).any():
        raise ValueError('hard-good map inputs before cast')
    good=raw[:,10].astype(bool); hard_good=good & (t[:,10] < .5)
    n_good,n_hard=int(good.sum()),int(hard_good.sum())
    if n_hard == 0 or 2*n_hard >= n_good: raise ValueError('hard-good group must be nonempty and below half of true-good rows')
    compensation=(n_good-2*n_hard)/(n_good-n_hard)
    if not (compensation>0 and compensation<1): raise ValueError('invalid positive compensation')
    w=np.ones(len(raw),dtype=np.float32);w[hard_good]=2.;w[good & ~hard_good]=compensation
    if not np.isclose(w[good].sum(),float(n_good),rtol=0,atol=1e-5) or not np.all(w[~good]==1):raise AssertionError('positive quality budget')
    return w,{'rows':int(len(raw)),'good_rows':n_good,'teacher_hard_good_rows':n_hard,'other_good_rows':int(n_good-n_hard),'hard_good_weight':2.0,'other_good_weight':float(compensation),'quality_positive_weight_sum':float(w[good].sum()),'quality_positive_weight_mean':float(w[good].mean()),'teacher_boundary':'teacher_target_t2_quality < 0.5'}


def weighted_kd_loss(logits: torch.Tensor, hard_target: torch.Tensor, teacher_t2: torch.Tensor, pos_weight: torch.Tensor, quality_weight: torch.Tensor) -> torch.Tensor:
    if logits.shape != hard_target.shape or logits.shape != teacher_t2.shape or quality_weight.shape != (len(logits),): raise ValueError('weighted KD tensor shape')
    hard=torch.nn.functional.binary_cross_entropy_with_logits(logits,hard_target,pos_weight=pos_weight,reduction='none')
    hard[:,10]=hard[:,10]*quality_weight
    soft=soft_bernoulli_cross_entropy(logits,teacher_t2,2.0)
    return .5*hard.mean()+.5*4.0*soft

def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def same_scaler(current: dict, reference: dict) -> bool:
    return current["columns"] == reference["columns"] and current["dropped"] == reference["dropped"] and current["fit_ids_sha256"] == reference["fit_ids_sha256"] and all(np.array_equal(current[key], reference[key]) for key in ("median", "mean", "std"))


def validate_historical_reference(record: dict, checkpoint: dict, checkpoint_path: Path, initial_path: Path, order_path: Path, expected_checkpoint_sha: str, dev: list[str], cal: list[str], held: list[str], seed: int, old_config_sha: str, old_teacher_sha: str) -> None:
    """Hard checkpoint is only a scaler/init/order lineage anchor, never a control output."""
    if record.get("arm") != "hard" or record.get("outer") != checkpoint.get("outer") or record.get("seed") != seed:
        raise ValueError("historical run identity")
    if record.get("checkpoint") != str(checkpoint_path) or record.get("checkpoint_sha256") != expected_checkpoint_sha:
        raise ValueError("historical checkpoint record")
    if checkpoint.get("arm") != "hard" or checkpoint.get("seed") != seed or checkpoint.get("epochs") != 40 or checkpoint.get("updates") != 40*((len(dev)+63)//64):
        raise ValueError("historical checkpoint recipe")
    if checkpoint.get("training_ids") != dev or checkpoint.get("calibration_ids") != cal or checkpoint.get("held_ids") != held:
        raise ValueError("historical checkpoint partitions")
    for key, ids in (("training_ids_sha256",dev),("calibration_ids_sha256",cal),("held_ids_sha256",held),("geometry_fit_ids_sha256",dev)):
        if checkpoint.get(key) != ids_sha256(ids) or record.get(key) != ids_sha256(ids):
            raise ValueError("historical ID hash")
    if checkpoint.get("initial_sha256") != sha(initial_path) or checkpoint.get("orders_sha256") != sha(order_path) or record.get("initial_sha256") != sha(initial_path) or record.get("orders_sha256") != sha(order_path):
        raise ValueError("historical init/order lineage")
    if checkpoint.get("teacher_inputs_sha256") != old_teacher_sha or checkpoint.get("config_sha256") != old_config_sha or checkpoint.get("teacher_meta_in_sample_on_dev") is not True:
        raise ValueError("historical teacher/config lineage")


def bootstrap(y, candidate, baseline, folds, seed):
    rng = np.random.default_rng(seed); values = []
    for _ in range(2000):
        rows = np.concatenate([rng.choice(np.flatnonzero(folds == outer), int((folds == outer).sum()), replace=True) for outer in range(3)])
        values.append(competition_score(y[rows], candidate[rows])["score"] - competition_score(y[rows], baseline[rows])["score"])
    return {"bootstrap_reps": 2000, "bootstrap_seed": int(seed), "score_delta_ci95": np.quantile(values, [.025, .975]).tolist()}


def validate(cfg: dict, config_path: Path) -> None:
    recipe = {"epochs": 40, "batch_size": 64, "learning_rate": .0005, "weight_decay": .01, "threads": 4, "interop_threads": 1, "width": 256, "seeds": [42,43], "temperature": 2.0, "hard_weight": .5, "soft_weight": .5, "gradient_clip": 5.0, "hard_good_weight": 2.0, "teacher_quality_boundary": 0.5, "bootstrap_reps": 2000}
    if cfg.get("recipe") != recipe or cfg.get("config_path") != str(config_path): raise ValueError("recipe/config")
    required={"scripts/train_nested_stack7_kd_good_weights_r01.py", "scripts/train_nested_stack7_distill_r01.py", "src/frozen_view_head_v2.py", "src/frozen_view_head.py", "src/tabular_pipeline.py", "src/block_calibration_v2.py", "src/calibration_thresholds.py", "src/metrics.py", "src/config.py", cfg["labels"], cfg["siglip_cache"], cfg["siglip_ids"], "data/siglip2_so400m384/config.json", "data/siglip2_so400m384/train_complete.json", cfg["data_root"]+"/train_features.csv", cfg["data_root"]+"/train_topology.csv", cfg["data_root"]+"/train_stat_v1.csv", cfg["old_teacher"], cfg["old_predictions"], cfg["old_recipes"], cfg["old_runs"], cfg["old_results"], cfg["old_config"], cfg["old_independent_audit"], cfg["splits"], "src/nested_seven_contract.py"}
    if set(cfg["input_sha256"]) != required: raise ValueError("static pin set")
    for path,digest in cfg["input_sha256"].items():
        if sha(path) != digest: raise ValueError("changed pin "+path)
    if not cfg["old_independent_audit_status"] == "passed": raise ValueError("old audit not passed")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());validate(cfg,args.config);cfg_sha=sha(args.config)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out,models=Path(cfg["output"]),Path(cfg["models"])
    if out.exists() or models.exists(): raise FileExistsError("fresh output/models")
    old_teacher=load_npz(cfg["old_teacher"]);old_predictions=load_npz(cfg["old_predictions"]);old_recipes=json.loads(Path(cfg["old_recipes"]).read_text());old_runs=json.loads(Path(cfg["old_runs"]).read_text());old_results=json.loads(Path(cfg["old_results"]).read_text())
    if old_results.get("config_sha256") != cfg["old_config_sha256"] or sha(cfg["old_config"]) != cfg["old_config_sha256"]: raise ValueError("old KD config lineage")
    all_ids=pd.read_csv(cfg["labels"],dtype={"item_id":str},usecols=["item_id"])["item_id"].astype(str).tolist()
    if len(all_ids)!=8964 or len(set(all_ids))!=8964 or old_predictions["pooled_item_id"].astype(str).tolist()!=all_ids:raise ValueError("canonical old pooled IDs")
    plan=json.loads(Path(cfg["splits"]).read_text());validate_plan(plan);splits=plan["outer_splits"]
    if [len(x["dev_ids"]) for x in splits]!=[3976,4025,3974] or [len(x["cal_ids"]) for x in splits]!=[1985,1974,1994] or [len(x["held_ids"]) for x in splits]!=[3003,2965,2996]:raise ValueError("outer split")
    audit=json.loads(Path(cfg["old_independent_audit"]).read_text())
    if audit.get("status") != "passed": raise ValueError("actual independent audit status")
    historical_runs={(x["outer"],x["seed"],x["arm"]):x for x in old_runs}
    if len(old_runs)!=12 or len(historical_runs)!=12: raise ValueError("historical run cardinality")
    views=cache_rows(cfg["siglip_cache"],cfg["siglip_ids"],all_ids);loc={x:i for i,x in enumerate(all_ids)};out.mkdir(parents=True);models.mkdir(parents=True);started=time.monotonic()
    # Stage 1a: every label/teacher-derived weight map is frozen before any student fit.
    maps={};map_records=[];raw={};runs=[]
    for outer in splits:
        number=int(outer["outer"]);dev=[str(x) for x in outer["dev_ids"]];ydev=read_labels(cfg["labels"],dev)
        ids_old=old_teacher[f"o{number}_item_id"].astype(str).tolist();t2=old_teacher[f"o{number}_teacher_target_t2"]
        if ids_old!=dev or t2.shape!=(len(dev),11):raise ValueError("saved teacher T2")
        weight,record=hard_good_weights(ydev,t2);maps[f"o{number}_item_id"]=np.asarray(dev,dtype="U36");maps[f"o{number}_teacher_t2"]=t2;maps[f"o{number}_quality_hard_weight"]=weight
        record.update({"outer":number,"ids_sha256":ids_sha256(dev),"teacher_t2_sha256":hashlib.sha256(t2.tobytes()).hexdigest(),"quality_weight_sha256":hashlib.sha256(weight.tobytes()).hexdigest()});map_records.append(record)
    maps_path=out/'hard_good_weight_maps_before_fit.npz';np.savez_compressed(maps_path,**maps);write_json(out/'hard_good_weight_manifest.json',{"status":"completed","maps_sha256":sha(maps_path),"records":map_records,"config_sha256":cfg_sha,"note":"Only quality hard-BCE coefficients are redistributed; all defect hard-BCE and all soft KD terms remain unit/unmodified. The positive coefficient sum is conserved, not the realized loss or gradient."})
    # Stage 1b: six candidate fits use the original KD init/orders/scalers and the frozen map.
    for outer in splits:
        number=int(outer["outer"]);dev,cal,held=[list(map(str,outer[x])) for x in ("dev_ids","cal_ids","held_ids")];ydev=read_labels(cfg["labels"],dev);teacher=maps[f"o{number}_teacher_t2"];quality_weight=maps[f"o{number}_quality_hard_weight"]
        g,scaler=prepare_geometry(cfg["data_root"],dev,cal+held);v=views[np.asarray([loc[x] for x in dev+cal+held])];vdev,vch=v[:len(dev)],v[len(dev):];gdev,gch=g[:len(dev)],g[len(dev):];raw[f"o{number}_item_id"]=np.asarray(cal+held,dtype="U36")
        pos=torch.from_numpy(np.sqrt((len(ydev)-ydev.sum(0))/np.maximum(ydev.sum(0),1)).clip(.75,6).astype(np.float32))
        for seed in cfg["recipe"]["seeds"]:
            init_path=Path(cfg["old_initial"][f"o{number}_seed{seed}"]);order_path=Path(cfg["old_orders"][f"o{number}_seed{seed}"]);reference_path=Path(cfg["old_geometry_checkpoint"][f"o{number}_seed{seed}"])
            for path,expected in ((init_path,cfg["old_initial_sha256"][f"o{number}_seed{seed}"]),(order_path,cfg["old_orders_sha256"][f"o{number}_seed{seed}"]),(reference_path,cfg["old_geometry_checkpoint_sha256"][f"o{number}_seed{seed}"])):
                if sha(path)!=expected:raise ValueError("changed historical init/order/geometry")
            reference=torch.load(reference_path,map_location="cpu",weights_only=False)
            historical=historical_runs.get((number,seed,"hard"))
            if historical is None: raise ValueError("missing historical hard reference")
            validate_historical_reference(historical,reference,reference_path,init_path,order_path,cfg["old_geometry_checkpoint_sha256"][f"o{number}_seed{seed}"],dev,cal,held,seed,cfg["old_config_sha256"],cfg["input_sha256"][cfg["old_teacher"]])
            if not same_scaler(scaler,reference["geometry_preprocessing"]):raise ValueError("historical geometry contract")
            with np.load(order_path,allow_pickle=False) as z:orders=[z[f"epoch{i}"].copy() for i in range(1,41)]
            if any(x.shape!=(len(dev),) for x in orders):raise ValueError("historical order shape")
            initial=torch.load(init_path,map_location="cpu",weights_only=False)
            torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);model.load_state_dict(initial,strict=True);fit_started=time.monotonic();opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);updates=0;losses=[]
            for epoch,order in enumerate(orders,1):
                model.train();rows=[]
                for start in range(0,len(order),64):
                    take=order[start:start+64];loss=weighted_kd_loss(model(torch.from_numpy(vdev[take]),torch.from_numpy(gdev[take])),torch.from_numpy(ydev[take]).float(),torch.from_numpy(teacher[take]),pos,torch.from_numpy(quality_weight[take]))
                    if not torch.isfinite(loss):raise FloatingPointError("loss")
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;rows.append(float(loss.detach()))
                sched.step();losses.append(float(np.mean(rows)))
                if epoch%5==0:
                    q={"pid":os.getpid(),"outer":number,"seed":seed,"epoch":epoch,"loss":losses[-1],"updates":updates,"elapsed_seconds":time.monotonic()-started,"label_stage":"dev_only"};write_json(out/'progress.json',q);print(json.dumps(q),flush=True)
            expected_updates=40*((len(dev)+63)//64)
            if updates!=expected_updates:raise AssertionError("updates")
            ck=models/f"o{number}_hard_good_weighted_kd_seed{seed}.pt";torch.save({"model":model.state_dict(),"outer":number,"seed":seed,"arm":"hard_good_weighted_kd","epochs":40,"updates":updates,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"geometry_preprocessing":scaler,"hard_good_weight_map_sha256":hashlib.sha256(quality_weight.tobytes()).hexdigest(),"hard_good_weight_summary":next(x for x in map_records if x['outer']==number),"teacher_inputs_sha256":sha(maps_path),"initial_sha256":sha(init_path),"orders_sha256":sha(order_path),"config_sha256":cfg_sha},ck)
            p=predict(model,vch,gch,64);reload=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);reload.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)["model"],strict=True);replay=predict(reload,vch,gch,64);err=float(np.abs(p-replay).max())
            if err!=0.:raise AssertionError("reload")
            key=f"o{number}_hard_good_weighted_kd_seed{seed}";raw[key+"_raw"]=p;runs.append({"outer":number,"seed":seed,"arm":"hard_good_weighted_kd","checkpoint":str(ck),"checkpoint_sha256":sha(ck),"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"geometry_fit_ids_sha256":scaler["fit_ids_sha256"],"initial_sha256":sha(init_path),"orders_sha256":sha(order_path),"cpu_replay_max_abs":err,"training_seconds":time.monotonic()-fit_started,"updates":updates,"loss_history":losses})
    raw_path=out/'raw_all_six_before_calibration_labels.npz';np.savez_compressed(raw_path,**raw);runs_path=out/'training_runs_before_calibration.json';write_json(runs_path,runs);raw_sha,runs_sha=sha(raw_path),sha(runs_path);write_json(out/'raw_complete_before_calibration_labels.json',{"status":"completed","raw_sha256":raw_sha,"runs_sha256":runs_sha,"maps_sha256":sha(maps_path),"config_sha256":cfg_sha})
    if sha(args.config)!=cfg_sha:raise ValueError("config changed")
    validate(cfg,args.config)
    frozen={"item_id":np.asarray(all_ids,dtype="U36")};recipes=[]
    for outer in splits:
        number=int(outer["outer"]);cal,held=[list(map(str,outer[x])) for x in ("cal_ids","held_ids")];ycal=read_labels(cfg["labels"],cal)
        for seed in cfg["recipe"]["seeds"]:
            key=f"o{number}_hard_good_weighted_kd_seed{seed}";p=raw[key+"_raw"];recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]);frozen[key+"_binary"]=apply_block_calibration_v2(p,p[:,:10],recipe);recipes.append({"outer":number,"seed":seed,"arm":"hard_good_weighted_kd","recipe":recipe,"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)})
    frozen_path=out/'recipes_binaries_before_held_labels.npz';np.savez_compressed(frozen_path,**frozen);recipe_path=out/'calibration_recipes.json';write_json(recipe_path,recipes);frozen_sha,recipe_sha=sha(frozen_path),sha(recipe_path);write_json(out/'recipes_complete_before_held_labels.json',{"status":"completed","raw_sha256":raw_sha,"binaries_sha256":frozen_sha,"recipes_sha256":recipe_sha,"config_sha256":cfg_sha})
    if sha(args.config)!=cfg_sha or sha(raw_path)!=raw_sha or sha(frozen_path)!=frozen_sha or sha(recipe_path)!=recipe_sha:raise AssertionError("stage mutation")
    validate(cfg,args.config)
    for record in runs:
        if sha(record["checkpoint"]) != record["checkpoint_sha256"]: raise AssertionError("checkpoint mutation")
    records={};pooled_ids=[];folds=[];pool_y=[];pool={"stack7_kd":{42:[],43:[]},"hard_good_weighted_kd":{42:[],43:[]}};pool_raw={k:{42:[],43:[]} for k in pool};pool_recon={k:{42:[],43:[]} for k in pool}
    old_recipe={(x['outer'],x['seed'],x['arm']):x['recipe'] for x in old_recipes}
    for outer in splits:
        number=int(outer['outer']);cal,held=[list(map(str,outer[x])) for x in ('cal_ids','held_ids')];y=read_labels(cfg['labels'],held);ncal=len(cal);row={}
        if old_predictions[f'o{number}_item_id'].astype(str).tolist()!=cal+held:raise ValueError('old per-outer IDs')
        for seed in cfg['recipe']['seeds']:
            row[str(seed)]={}
            key=f'o{number}_stack7_kd_seed{seed}';pold=old_predictions[key+'_raw'][ncal:];bold=old_predictions[key+'_binary'][ncal:];rold=old_recipe[(number,seed,'stack7_kd')];row[str(seed)]['stack7_kd']=metrics(y,pold,bold,rold);pool['stack7_kd'][seed].append(bold);pool_raw['stack7_kd'][seed].append(pold);pool_recon['stack7_kd'][seed].append(enforce_quality_consistency(pold,rold['quality']['alpha'],rold['quality']['rule']))
            key=f'o{number}_hard_good_weighted_kd_seed{seed}';p=raw[key+'_raw'][ncal:];b=frozen[key+'_binary'][ncal:];recipe=next(x['recipe'] for x in recipes if x['outer']==number and x['seed']==seed);row[str(seed)]['hard_good_weighted_kd']=metrics(y,p,b,recipe);pool['hard_good_weighted_kd'][seed].append(b);pool_raw['hard_good_weighted_kd'][seed].append(p);pool_recon['hard_good_weighted_kd'][seed].append(enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule']))
        records[f'o{number}']=row;pool_y.append(y);pooled_ids+=held;folds += [number]*len(held)
    if len(pooled_ids)!=8964 or len(set(pooled_ids))!=8964 or set(pooled_ids)!=set(all_ids): raise ValueError("held coverage")
    y=np.concatenate(pool_y);fold=np.asarray(folds,np.int8);pooled_location={x:i for i,x in enumerate(pooled_ids)};order=np.asarray([pooled_location[x] for x in all_ids]);pooled={};comparisons=[]
    for seed in cfg['recipe']['seeds']:
        pooled[str(seed)]={}
        for arm in pool:
            p=np.concatenate(pool_raw[arm][seed]);recon=np.concatenate(pool_recon[arm][seed]);b=np.concatenate(pool[arm][seed]);pooled[str(seed)][arm]=metrics(y,p,b,reconciled=recon)
        c,b=pooled[str(seed)]['hard_good_weighted_kd'],pooled[str(seed)]['stack7_kd'];comparisons.append({'pooled_outer_held':True,'seed':seed,'comparison':'hardGoodKD-trueKD','score_delta':c['score']['score']-b['score']['score'],'quality_f1_delta':c['score']['quality_f1']-b['score']['quality_f1'],'weighted_defect_f1_delta':c['score']['artefacts_f1']-b['score']['artefacts_f1'],**bootstrap(y,np.concatenate(pool['hard_good_weighted_kd'][seed]),np.concatenate(pool['stack7_kd'][seed]),fold,20260910+seed)})
    payload=dict(raw);payload.update({k:v for k,v in frozen.items() if k!='item_id'});payload['pooled_item_id']=np.asarray(all_ids,dtype='U36');payload['pooled_outer_fold']=fold[order]
    for seed in cfg['recipe']['seeds']:
        for arm in pool:
            name=f'pooled_oof_{arm}_seed{seed}';payload[name+'_raw']=np.concatenate(pool_raw[arm][seed])[order];payload[name+'_reconciled']=np.concatenate(pool_recon[arm][seed])[order];payload[name+'_binary']=np.concatenate(pool[arm][seed])[order]
    np.savez_compressed(out/'predictions.npz',**payload)
    write_json(out/'results.json',{'status':'completed','fits':len(runs),'hard_good_weight_maps':json.loads((out/'hard_good_weight_manifest.json').read_text()),'training_runs':runs,'per_outer':records,'pooled_outer_held':pooled,'comparisons':comparisons,'raw_sha256':raw_sha,'frozen_sha256':frozen_sha,'recipes_sha256':recipe_sha,'config_sha256':cfg_sha,'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-started,'limitations':['Teacher Stack7 meta is in-sample on outer dev; hard-good score is not cross-fitted difficulty.','Outer folds are reused development data; no promotion or seed selection.']})
if __name__=='__main__':main()
