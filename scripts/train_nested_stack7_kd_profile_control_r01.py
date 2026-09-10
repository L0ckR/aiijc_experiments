"""Profile-permuted Stack7 teacher control for the completed nested KD run.

Only teacher-row correspondence changes: within each exact dev 11-label profile,
complete temperature-two teacher vectors are cyclically permuted.  The student
still receives label-profile-conditioned teacher vectors, so this is not a
control for profile supervision itself.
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
from scripts.train_nested_stack7_distill_r01 import cache_rows, prepare_geometry, predict, loss_for_arm, metrics, read_labels, sha, write_json


def profile_permutation(ids: list[str], labels: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """Return donor row positions; every non-singleton group is a derangement."""
    original = np.asarray(labels)
    if original.shape != (len(ids), 11) or not np.isin(original, [0, 1]).all() or len(ids) != len(set(ids)):
        raise ValueError("profile permutation input before cast")
    labels = original.astype(np.uint16, copy=False)
    profile = (labels * (np.uint16(1) << np.arange(11, dtype=np.uint16))).sum(axis=1)
    donor = np.empty(len(ids), dtype=np.int64); rng = np.random.default_rng(seed); groups = []
    for code in np.unique(profile):
        members = np.flatnonzero(profile == code)
        shuffled = rng.permutation(members)
        donor[shuffled] = np.roll(shuffled, -1) if len(shuffled) > 1 else shuffled
        groups.append({"profile_code": int(code), "rows": int(len(members)), "singleton": bool(len(members) == 1), "fixed_points": int((donor[members] == members).sum())})
    if not np.array_equal(labels, labels[donor]) or np.any((donor == np.arange(len(ids))) & (np.bincount(profile, minlength=2048)[profile] > 1)):
        raise AssertionError("profile permutation contract")
    return donor, {"seed": int(seed), "profiles": groups, "profile_count": int(len(groups)), "singleton_profiles": int(sum(x["singleton"] for x in groups)), "non_singleton_fixed_points": int(sum(x["fixed_points"] for x in groups if not x["singleton"]))}


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def same_scaler(current: dict, reference: dict) -> bool:
    return current["columns"] == reference["columns"] and current["dropped"] == reference["dropped"] and current["fit_ids_sha256"] == reference["fit_ids_sha256"] and all(np.array_equal(current[key], reference[key]) for key in ("median", "mean", "std"))


def bootstrap(y, candidate, baseline, folds, seed):
    rng = np.random.default_rng(seed); values = []
    for _ in range(2000):
        rows = np.concatenate([rng.choice(np.flatnonzero(folds == outer), int((folds == outer).sum()), replace=True) for outer in range(3)])
        values.append(competition_score(y[rows], candidate[rows])["score"] - competition_score(y[rows], baseline[rows])["score"])
    return {"bootstrap_reps": 2000, "bootstrap_seed": int(seed), "score_delta_ci95": np.quantile(values, [.025, .975]).tolist()}


def validate(cfg: dict, config_path: Path) -> None:
    recipe = {"epochs": 40, "batch_size": 64, "learning_rate": .0005, "weight_decay": .01, "threads": 4, "interop_threads": 1, "width": 256, "seeds": [42,43], "temperature": 2.0, "hard_weight": .5, "soft_weight": .5, "gradient_clip": 5.0, "permutation_seed_base": 20260910, "bootstrap_reps": 2000}
    if cfg.get("recipe") != recipe or cfg.get("config_path") != str(config_path): raise ValueError("recipe/config")
    required={"scripts/train_nested_stack7_kd_profile_control_r01.py", "scripts/train_nested_stack7_distill_r01.py", "src/frozen_view_head_v2.py", "src/frozen_view_head.py", "src/tabular_pipeline.py", "src/block_calibration_v2.py", "src/calibration_thresholds.py", "src/metrics.py", "src/config.py", cfg["labels"], cfg["siglip_cache"], cfg["siglip_ids"], "data/siglip2_so400m384/config.json", "data/siglip2_so400m384/train_complete.json", cfg["data_root"]+"/train_features.csv", cfg["data_root"]+"/train_topology.csv", cfg["data_root"]+"/train_stat_v1.csv", cfg["old_teacher"], cfg["old_predictions"], cfg["old_recipes"], cfg["old_runs"], cfg["old_results"], cfg["old_config"], cfg["old_independent_audit"], cfg["splits"], "src/nested_seven_contract.py"}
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
    views=cache_rows(cfg["siglip_cache"],cfg["siglip_ids"],all_ids);loc={x:i for i,x in enumerate(all_ids)};out.mkdir(parents=True);models.mkdir(parents=True);started=time.monotonic()
    # Stage 1a: persist all profile maps and permuted complete teacher vectors before any new fit.
    perm_arrays={}; perm_records=[]; raw={};runs=[]
    for outer in splits:
        number=int(outer["outer"]);dev=[str(x) for x in outer["dev_ids"]];ydev=read_labels(cfg["labels"],dev)
        ids_old=old_teacher[f"o{number}_item_id"].astype(str).tolist(); t2=old_teacher[f"o{number}_teacher_target_t2"]
        if ids_old!=dev or t2.shape!=(len(dev),11) or not np.isfinite(t2).all():raise ValueError("saved teacher T2")
        donor,record=profile_permutation(dev,ydev,20260910+number);permuted=t2[donor]
        perm_arrays[f"o{number}_item_id"]=np.asarray(dev,dtype="U36");perm_arrays[f"o{number}_donor_item_id"]=np.asarray(np.asarray(dev)[donor],dtype="U36");perm_arrays[f"o{number}_profile_permuted_teacher_t2"]=permuted;record.update({"outer":number,"ids_sha256":ids_sha256(dev),"teacher_t2_sha256":hashlib.sha256(t2.tobytes()).hexdigest(),"permuted_teacher_t2_sha256":hashlib.sha256(permuted.tobytes()).hexdigest()});perm_records.append(record)
    perm_path=out/'profile_permuted_teacher_before_fit.npz';np.savez_compressed(perm_path,**perm_arrays);write_json(out/'profile_permutation_manifest.json',{"status":"completed","permutation_sha256":sha(perm_path),"records":perm_records,"config_sha256":cfg_sha,"note":"Vectors are permuted only inside exact full11 dev-label profiles; singleton rows remain unchanged."})
    # Stage 1b: each fit uses the saved map and its own outer-dev hard labels only.
    for outer in splits:
        number=int(outer["outer"]);dev,cal,held=[list(map(str,outer[x])) for x in ("dev_ids","cal_ids","held_ids")]; ydev=read_labels(cfg["labels"],dev);permuted=perm_arrays[f"o{number}_profile_permuted_teacher_t2"]
        donor=np.asarray([dev.index(x) for x in perm_arrays[f"o{number}_donor_item_id"].astype(str).tolist()],dtype=np.int64)
        g,scaler=prepare_geometry(cfg["data_root"],dev,cal+held);v=views[np.asarray([loc[x] for x in dev+cal+held])];vdev,vch=v[:len(dev)],v[len(dev):];gdev,gch=g[:len(dev)],g[len(dev):];raw[f"o{number}_item_id"]=np.asarray(cal+held,dtype="U36")
        pos=torch.from_numpy(np.sqrt((len(ydev)-ydev.sum(0))/np.maximum(ydev.sum(0),1)).clip(.75,6).astype(np.float32));hard_bce=torch.nn.BCEWithLogitsLoss(pos_weight=pos)
        for seed in cfg["recipe"]["seeds"]:
            init_path=Path(cfg["old_initial"][f"o{number}_seed{seed}"]);order_path=Path(cfg["old_orders"][f"o{number}_seed{seed}"]);reference_path=Path(cfg["old_geometry_checkpoint"][f"o{number}_seed{seed}"])
            for path,expected in ((init_path,cfg["old_initial_sha256"][f"o{number}_seed{seed}"]),(order_path,cfg["old_orders_sha256"][f"o{number}_seed{seed}"]),(reference_path,cfg["old_geometry_checkpoint_sha256"][f"o{number}_seed{seed}"])):
                if sha(path)!=expected:raise ValueError("changed historical init/order/geometry")
            reference=torch.load(reference_path,map_location="cpu",weights_only=False)
            if reference["training_ids"]!=dev or reference["seed"]!=seed or not same_scaler(scaler,reference["geometry_preprocessing"]):raise ValueError("historical geometry contract")
            with np.load(order_path,allow_pickle=False) as z:orders=[z[f"epoch{i}"].copy() for i in range(1,41)]
            if any(x.shape!=(len(dev),) for x in orders):raise ValueError("historical order shape")
            initial=torch.load(init_path,map_location="cpu",weights_only=False)
            torch.manual_seed(seed);np.random.seed(seed);model=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);model.load_state_dict(initial,strict=True);fit_started=time.monotonic();opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);updates=0;losses=[]
            for epoch,order in enumerate(orders,1):
                model.train();rows=[]
                for start in range(0,len(order),64):
                    take=order[start:start+64];loss=loss_for_arm(model(torch.from_numpy(vdev[take]),torch.from_numpy(gdev[take])),torch.from_numpy(ydev[take]).float(),torch.from_numpy(permuted[take]),hard_bce,"stack7_kd",2.0)
                    if not torch.isfinite(loss):raise FloatingPointError("loss")
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;rows.append(float(loss.detach()))
                sched.step();losses.append(float(np.mean(rows)))
                if epoch%5==0:
                    q={"pid":os.getpid(),"outer":number,"seed":seed,"epoch":epoch,"loss":losses[-1],"updates":updates,"elapsed_seconds":time.monotonic()-started,"label_stage":"dev_only"};write_json(out/'progress.json',q);print(json.dumps(q),flush=True)
            expected_updates=40*((len(dev)+63)//64)
            if updates!=expected_updates:raise AssertionError("updates")
            ck=models/f"o{number}_profile_permuted_kd_seed{seed}.pt";torch.save({"model":model.state_dict(),"outer":number,"seed":seed,"arm":"profile_permuted_kd","epochs":40,"updates":updates,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"geometry_preprocessing":scaler,"initial_sha256":sha(init_path),"orders_sha256":sha(order_path),"permutation_sha256":hashlib.sha256(donor.tobytes()).hexdigest(),"config_sha256":cfg_sha},ck)
            p=predict(model,vch,gch,64);reload=FrozenViewHeadV2(2304,g.shape[1],targets=11,width=256);reload.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)["model"],strict=True);replay=predict(reload,vch,gch,64);err=float(np.abs(p-replay).max())
            if err!=0.:raise AssertionError("reload")
            key=f"o{number}_profile_permuted_kd_seed{seed}";raw[key+"_raw"]=p;runs.append({"outer":number,"seed":seed,"arm":"profile_permuted_kd","checkpoint":str(ck),"checkpoint_sha256":sha(ck),"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"geometry_fit_ids_sha256":scaler["fit_ids_sha256"],"initial_sha256":sha(init_path),"orders_sha256":sha(order_path),"cpu_replay_max_abs":err,"training_seconds":time.monotonic()-fit_started,"updates":updates,"loss_history":losses})
    raw_path=out/'raw_all_six_before_calibration_labels.npz';np.savez_compressed(raw_path,**raw);runs_path=out/'training_runs_before_calibration.json';write_json(runs_path,runs);raw_sha,runs_sha=sha(raw_path),sha(runs_path);write_json(out/'raw_complete_before_calibration_labels.json',{"status":"completed","raw_sha256":raw_sha,"runs_sha256":runs_sha,"permutation_sha256":sha(perm_path),"config_sha256":cfg_sha})
    # Stage 2: each outer calibration labels only after six raw/reloads are frozen.
    if sha(args.config)!=cfg_sha:raise ValueError("config changed")
    validate(cfg,args.config)
    frozen={"item_id":np.asarray(all_ids,dtype="U36")};recipes=[]
    for outer in splits:
        number=int(outer["outer"]);cal,held=[list(map(str,outer[x])) for x in ("cal_ids","held_ids")];ycal=read_labels(cfg["labels"],cal)
        for seed in cfg["recipe"]["seeds"]:
            key=f"o{number}_profile_permuted_kd_seed{seed}";p=raw[key+"_raw"];recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]);frozen[key+"_binary"]=apply_block_calibration_v2(p,p[:,:10],recipe);recipes.append({"outer":number,"seed":seed,"arm":"profile_permuted_kd","recipe":recipe,"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)})
    frozen_path=out/'recipes_binaries_before_held_labels.npz';np.savez_compressed(frozen_path,**frozen);recipe_path=out/'calibration_recipes.json';write_json(recipe_path,recipes);frozen_sha,recipe_sha=sha(frozen_path),sha(recipe_path);write_json(out/'recipes_complete_before_held_labels.json',{"status":"completed","raw_sha256":raw_sha,"binaries_sha256":frozen_sha,"recipes_sha256":recipe_sha,"config_sha256":cfg_sha})
    # Stage 3: held labels, with old true-KD/hard frozen arrays only as scored references.
    if sha(args.config)!=cfg_sha or sha(raw_path)!=raw_sha or sha(frozen_path)!=frozen_sha or sha(recipe_path)!=recipe_sha:raise AssertionError("stage mutation")
    validate(cfg,args.config)
    for record in runs:
        if sha(record["checkpoint"]) != record["checkpoint_sha256"]: raise AssertionError("checkpoint mutation")
    records={};pooled_ids=[];folds=[];pool_y=[];pool={"hard":{42:[],43:[]},"stack7_kd":{42:[],43:[]},"profile_permuted_kd":{42:[],43:[]}};pool_raw={k:{42:[],43:[]} for k in pool};pool_recon={k:{42:[],43:[]} for k in pool}
    old_recipe={(x['outer'],x['seed'],x['arm']):x['recipe'] for x in old_recipes}
    for outer in splits:
        number=int(outer['outer']);cal,held=[list(map(str,outer[x])) for x in ('cal_ids','held_ids')];y=read_labels(cfg['labels'],held);ncal=len(cal);row={}
        if old_predictions[f'o{number}_item_id'].astype(str).tolist()!=cal+held:raise ValueError('old per-outer IDs')
        for seed in cfg['recipe']['seeds']:
            row[str(seed)]={}
            for arm in ('hard','stack7_kd'):
                key=f'o{number}_{arm}_seed{seed}';p=old_predictions[key+'_raw'][ncal:];b=old_predictions[key+'_binary'][ncal:];recipe=old_recipe[(number,seed,arm)];row[str(seed)][arm]=metrics(y,p,b,recipe);pool[arm][seed].append(b);pool_raw[arm][seed].append(p);pool_recon[arm][seed].append(enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule']))
            key=f'o{number}_profile_permuted_kd_seed{seed}';p=raw[key+'_raw'][ncal:];b=frozen[key+'_binary'][ncal:];recipe=next(x['recipe'] for x in recipes if x['outer']==number and x['seed']==seed);row[str(seed)]['profile_permuted_kd']=metrics(y,p,b,recipe);pool['profile_permuted_kd'][seed].append(b);pool_raw['profile_permuted_kd'][seed].append(p);pool_recon['profile_permuted_kd'][seed].append(enforce_quality_consistency(p,recipe['quality']['alpha'],recipe['quality']['rule']))
        records[f'o{number}']=row;pool_y.append(y);pooled_ids+=held;folds += [number]*len(held)
    if len(pooled_ids)!=8964 or len(set(pooled_ids))!=8964 or set(pooled_ids)!=set(all_ids): raise ValueError("held coverage")
    y=np.concatenate(pool_y);fold=np.asarray(folds,np.int8);pooled_location={x:i for i,x in enumerate(pooled_ids)};order=np.asarray([pooled_location[x] for x in all_ids]);pooled={};comparisons=[]
    for seed in cfg['recipe']['seeds']:
        pooled[str(seed)]={}
        for arm in pool:
            p=np.concatenate(pool_raw[arm][seed]);recon=np.concatenate(pool_recon[arm][seed]);b=np.concatenate(pool[arm][seed]);pooled[str(seed)][arm]=metrics(y,p,b,reconciled=recon)
        for candidate,base,label in [('stack7_kd','profile_permuted_kd','trueKD-permutedKD'),('profile_permuted_kd','hard','permutedKD-hard')]:
            c,b=pooled[str(seed)][candidate],pooled[str(seed)][base];comparisons.append({'pooled_outer_held':True,'seed':seed,'comparison':label,'score_delta':c['score']['score']-b['score']['score'],'quality_f1_delta':c['score']['quality_f1']-b['score']['quality_f1'],'weighted_defect_f1_delta':c['score']['artefacts_f1']-b['score']['artefacts_f1'],**bootstrap(y,np.concatenate(pool[candidate][seed]),np.concatenate(pool[base][seed]),fold,20260910+seed)})
    payload=dict(raw);payload.update({k:v for k,v in frozen.items() if k!='item_id'});payload['pooled_item_id']=np.asarray(all_ids,dtype='U36');payload['pooled_outer_fold']=fold[order]
    for seed in cfg['recipe']['seeds']:
        for arm in pool:
            name=f'pooled_oof_{arm}_seed{seed}';payload[name+'_raw']=np.concatenate(pool_raw[arm][seed])[order];payload[name+'_reconciled']=np.concatenate(pool_recon[arm][seed])[order];payload[name+'_binary']=np.concatenate(pool[arm][seed])[order]
    np.savez_compressed(out/'predictions.npz',**payload)
    write_json(out/'results.json',{'status':'completed','fits':len(runs),'permutation':json.loads((out/'profile_permutation_manifest.json').read_text()),'training_runs':runs,'per_outer':records,'pooled_outer_held':pooled,'comparisons':comparisons,'raw_sha256':raw_sha,'frozen_sha256':frozen_sha,'recipes_sha256':recipe_sha,'config_sha256':cfg_sha,'input_sha256':cfg['input_sha256'],'seconds':time.monotonic()-started,'limitations':['Profile permutation preserves teacher vectors within exact labels; it does not remove label-profile supervision.','All outer folds are reused development data; control requires independent audit.']})
if __name__=='__main__':main()
