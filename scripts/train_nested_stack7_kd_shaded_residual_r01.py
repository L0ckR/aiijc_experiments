"""Matched shaded-CLIP residual control over the frozen SigLIP Stack7-KD student.

Both arms retain the exact original KD loss, base initialization and epoch orders.
Only the shaded arm enables a zero-initialized residual from a frozen shaded-CLIP
cache; the zero arm returns the original base before any branch computation.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256, validate_plan
from src.shaded_siglip_kd_residual_head import ShadedSiglipKDResidualHead
from scripts.train_nested_stack7_distill_r01 import cache_rows, prepare_geometry, predict as base_predict, loss_for_arm, metrics, read_labels, sha, write_json

ARMS = ("zero", "shaded")

def load_ids(path):
    return pd.read_csv(path,dtype={"item_id":str},usecols=["item_id"])["item_id"].astype(str).tolist()

def shaded_rows(cache, ids_path, wanted):
    ids=load_ids(ids_path); loc=pd.Index(ids).get_indexer(wanted)
    if len(ids)!=len(set(ids)) or (loc<0).any(): raise ValueError("shaded cache ID coverage")
    raw=np.asarray(np.load(cache,mmap_mode="r")[loc],dtype=np.float32)
    if raw.shape!=(len(wanted),6,2048) or not np.isfinite(raw).all(): raise ValueError("invalid shaded cache")
    norm=np.linalg.norm(raw,axis=-1,keepdims=True)
    if not np.isfinite(norm).all() or (norm<=0).any(): raise ValueError("zero/nonfinite shaded view")
    value=raw/norm
    if not np.isfinite(value).all(): raise ValueError("invalid shaded L2")
    return value.astype(np.float32)

def same_scaler(a,b):
    return a["columns"]==b["columns"] and a["dropped"]==b["dropped"] and a["fit_ids_sha256"]==b["fit_ids_sha256"] and all(np.array_equal(a[k],b[k]) for k in ("median","mean","std"))

def predict(model,views,geometry,shaded,enabled,batch_size=64):
    if not(len(views)==len(geometry)==len(shaded)): raise ValueError("prediction rows")
    out=[]; model.eval()
    with torch.inference_mode():
        for start in range(0,len(views),batch_size):
            # Match historical advanced-index/materialized CPU batches.
            sl=slice(start,start+batch_size)
            v=torch.from_numpy(np.array(views[sl],dtype=np.float32,copy=True)); g=torch.from_numpy(np.array(geometry[sl],dtype=np.float32,copy=True)); s=torch.from_numpy(np.array(shaded[sl],dtype=np.float32,copy=True))
            out.append(torch.sigmoid(model(v,g,s,enabled)).numpy())
    value=np.concatenate(out).astype(np.float64)
    if value.shape!=(len(views),11) or not np.isfinite(value).all() or (value<0).any() or (value>1).any(): raise ValueError("invalid prediction")
    return value

def validate(cfg, config_path):
    recipe={"epochs":40,"batch_size":64,"learning_rate":0.0005,"weight_decay":0.01,"threads":4,"interop_threads":1,"width":256,"seeds":[42,43],"arms":["zero","shaded"],"temperature":2.0,"hard_weight":0.5,"soft_weight":0.5,"gradient_clip":5.0,"shaded_dim":2048,"shaded_project_dim":256,"shaded_pooling":["mean","max","std"],"shaded_l2_per_view":True,"branch_dropout":0.0,"bootstrap_reps":2000}
    if cfg.get("recipe")!=recipe or cfg.get("config_path")!=str(config_path): raise ValueError("fixed recipe/config")
    required=set(cfg["required_inputs"])
    if set(cfg.get("input_sha256",{}))!=required: raise ValueError("exact required pin set")
    for p,h in cfg["input_sha256"].items():
        if sha(p)!=h: raise ValueError("changed input pin "+p)

def recheck(cfg,path,start):
    if sha(path)!=start: raise ValueError("config changed")
    validate(cfg,path)

def old_data(cfg):
    with np.load(cfg["old_teacher"],allow_pickle=False) as z: teacher={k:z[k].copy() for k in z.files}
    with np.load(cfg["old_predictions"],allow_pickle=False) as z: pred={k:z[k].copy() for k in z.files}
    recipes=json.loads(Path(cfg["old_recipes"]).read_text()); runs=json.loads(Path(cfg["old_runs"]).read_text()); results=json.loads(Path(cfg["old_results"]).read_text())
    if results.get("config_sha256")!=cfg["old_config_sha256"] or sha(cfg["old_config"])!=cfg["old_config_sha256"]: raise ValueError("old KD config lineage")
    if not json.loads(Path(cfg["old_independent_audit"]).read_text()).get("status")=="passed": raise ValueError("old audit")
    return teacher,pred,recipes,runs

def validate_original_kd_lineage(cfg, plan, oldruns, oldpred):
    """Fail closed against the twelve actual original KD run records/checkpoints."""
    expected={(int(o["outer"]), seed, arm) for o in plan["outer_splits"] for seed in (42,43) for arm in ("hard","stack7_kd")}
    indexed={(int(r["outer"]),int(r["seed"]),r["arm"]):r for r in oldruns}
    if set(indexed)!=expected: raise ValueError("original KD run cardinality/arms")
    for outer in plan["outer_splits"]:
        o=int(outer["outer"]); dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")]
        if oldpred[f"o{o}_item_id"].astype(str).tolist()!=cal+held: raise ValueError("original prediction outer order")
        for seed in (42,43):
            tag=f"o{o}_seed{seed}"; init_h=cfg["old_initial_sha256"][tag]; order_h=cfg["old_orders_sha256"][tag]
            for arm in ("hard","stack7_kd"):
                r=indexed[(o,seed,arm)]; ck=Path(r["checkpoint"])
                if (r.get("checkpoint_sha256")!=sha(ck) or r.get("training_ids_sha256")!=ids_sha256(dev) or r.get("calibration_ids_sha256")!=ids_sha256(cal) or r.get("held_ids_sha256")!=ids_sha256(held) or r.get("initial_sha256")!=init_h or r.get("orders_sha256")!=order_h or r.get("updates")!=40*((len(dev)+63)//64)):
                    raise ValueError("original run summary lineage")
                state=torch.load(ck,map_location="cpu",weights_only=False)
                required={"outer":o,"seed":seed,"arm":arm,"epochs":40,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"initial_sha256":init_h,"orders_sha256":order_h,"config_sha256":cfg["old_config_sha256"],"teacher_inputs_sha256":cfg["input_sha256"][cfg["old_teacher"]]}
                if any(state.get(k)!=v for k,v in required.items()): raise ValueError("original checkpoint lineage")
            with np.load(cfg["old_orders"][tag],allow_pickle=False) as z:
                actual=[z[f"epoch{i}"].copy() for i in range(1,41)]
            gen=torch.Generator().manual_seed(seed); expected_orders=[torch.randperm(len(dev),generator=gen).numpy().astype(np.int32) for _ in range(40)]
            if any(not np.array_equal(a,b) for a,b in zip(actual,expected_orders)): raise ValueError("original order values")
    return indexed

def bootstrap(y,candidate,base,fold,seed):
    rng=np.random.default_rng(seed); values=[]
    for _ in range(2000):
        ix=np.concatenate([rng.choice(np.flatnonzero(fold==o),int((fold==o).sum()),replace=True) for o in range(3)])
        values.append(competition_score(y[ix],candidate[ix])["score"]-competition_score(y[ix],base[ix])["score"])
    return {"bootstrap_reps":2000,"bootstrap_seed":int(seed),"score_delta_ci95":np.quantile(values,[.025,.975]).tolist()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True,type=Path);args=ap.parse_args(); cfg=json.loads(args.config.read_text()); validate(cfg,args.config); cfg_sha=sha(args.config)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out,models=Path(cfg["output"]),Path(cfg["models"])
    if out.exists() or models.exists(): raise FileExistsError("fresh output/models required")
    teacher,oldpred,oldrecipes,oldruns=old_data(cfg); all_ids=load_ids(cfg["labels"]); plan=json.loads(Path(cfg["splits"]).read_text());validate_plan(plan); oldrun_index=validate_original_kd_lineage(cfg,plan,oldruns,oldpred)
    if len(all_ids)!=8964 or len(set(all_ids))!=8964 or all_ids!=plan["item_ids"] or oldpred["pooled_item_id"].astype(str).tolist()!=all_ids: raise ValueError("canonical IDs")
    views=cache_rows(cfg["siglip_cache"],cfg["siglip_ids"],all_ids); shaded=shaded_rows(cfg["shaded_cache"],cfg["shaded_ids"],all_ids); loc={x:i for i,x in enumerate(all_ids)}
    out.mkdir(parents=True); models.mkdir(parents=True); started=time.monotonic(); raw={"item_id":np.asarray(all_ids,dtype="U36")}; runs=[]; lineage=[]
    # Fit stage: each model uses only its outer dev labels/teacher. No calibration fitting occurs here.
    for outer in plan["outer_splits"]:
      o=int(outer["outer"]);dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")]; y=read_labels(cfg["labels"],dev); t=teacher[f"o{o}_teacher_target_t2"]
      if teacher[f"o{o}_item_id"].astype(str).tolist()!=dev or t.shape!=y.shape: raise ValueError("teacher dev order")
      g,scale=prepare_geometry(cfg["data_root"],dev,cal+held); idx=np.asarray([loc[x] for x in dev+cal+held]); v=views[idx]; s=shaded[idx]; raw[f"o{o}_item_id"]=np.asarray(cal+held,dtype="U36")
      pos=torch.from_numpy(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32)); bce=torch.nn.BCEWithLogitsLoss(pos_weight=pos)
      for seed in cfg["recipe"]["seeds"]:
        tag=f"o{o}_seed{seed}"; init=Path(cfg["old_initial"][tag]); orders_path=Path(cfg["old_orders"][tag]); reference=Path(cfg["old_geometry_checkpoint"][tag])
        for p,h in ((init,cfg["old_initial_sha256"][tag]),(orders_path,cfg["old_orders_sha256"][tag]),(reference,cfg["old_geometry_checkpoint_sha256"][tag])):
            if sha(p)!=h: raise ValueError("changed historical state")
        ref=torch.load(reference,map_location="cpu",weights_only=False)
        if ref.get("training_ids")!=dev or ref.get("seed")!=seed or ref.get("arm")!="hard" or not same_scaler(scale,ref["geometry_preprocessing"]): raise ValueError("historical base/scaler lineage")
        with np.load(orders_path,allow_pickle=False) as z: orders=[z[f"epoch{i}"].copy() for i in range(1,41)]
        if any(x.shape!=(len(dev),) for x in orders): raise ValueError("orders")
        initial=torch.load(init,map_location="cpu",weights_only=False)
        lineage.append({"outer":o,"seed":seed,"initial":str(init),"initial_sha256":sha(init),"orders":str(orders_path),"orders_sha256":sha(orders_path),"geometry_reference":str(reference),"geometry_reference_sha256":sha(reference),"fit_ids_sha256":ids_sha256(dev)})
        for arm in ARMS:
          torch.manual_seed(seed);np.random.seed(seed); model=ShadedSiglipKDResidualHead(g.shape[1],256); model.base.load_state_dict(initial,strict=True)
          opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);losses=[];updates=0; began=time.monotonic()
          for epoch,order in enumerate(orders,1):
            model.train(); es=[]
            for start in range(0,len(order),64):
              take=order[start:start+64]; logits=model(torch.from_numpy(v[take]),torch.from_numpy(g[take]),torch.from_numpy(s[take]),arm=="shaded")
              loss=loss_for_arm(logits,torch.from_numpy(y[take]).float(),torch.from_numpy(t[take]),bce,"stack7_kd",2.0)
              if not torch.isfinite(loss): raise FloatingPointError("loss")
              opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;es.append(float(loss.detach()))
            sch.step();losses.append(float(np.mean(es)))
            if epoch%5==0:
              progress={"pid":os.getpid(),"outer":o,"seed":seed,"arm":arm,"epoch":epoch,"loss":losses[-1],"successful_updates":updates,"elapsed_seconds":time.monotonic()-started,"label_stage":"dev_only"};write_json(out/"progress.json",progress);print(json.dumps(progress),flush=True)
          if updates!=40*((len(dev)+63)//64): raise AssertionError("updates")
          ck=models/f"o{o}_{arm}_seed{seed}.pt"; torch.save({"model":model.state_dict(),"outer":o,"seed":seed,"arm":arm,"enabled":arm=="shaded","epochs":40,"updates":updates,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"geometry_preprocessing":scale,"geometry_fit_ids_sha256":scale["fit_ids_sha256"],"initial_sha256":sha(init),"orders_sha256":sha(orders_path),"teacher_inputs_sha256":sha(cfg["old_teacher"]),"shaded_cache_sha256":sha(cfg["shaded_cache"]),"shaded_l2_per_view":True,"config_sha256":cfg_sha},ck)
          p=predict(model,v[len(dev):],g[len(dev):],s[len(dev):],arm=="shaded")
          reload=ShadedSiglipKDResidualHead(g.shape[1],256); reload.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["model"],strict=True); replay=predict(reload,v[len(dev):],g[len(dev):],s[len(dev):],arm=="shaded"); err=float(np.abs(p-replay).max())
          if err!=0.:raise AssertionError("reload")
          key=f"o{o}_{arm}_seed{seed}"; raw[key+"_raw"]=p
          if arm=="zero":
            old=oldpred[f"o{o}_stack7_kd_seed{seed}_raw"]
            if not np.array_equal(p,old): raise AssertionError("zero arm must reproduce original KD raw exactly")
          runs.append({"outer":o,"seed":seed,"arm":arm,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"initial_sha256":sha(init),"orders_sha256":sha(orders_path),"geometry_fit_ids_sha256":scale["fit_ids_sha256"],"cpu_replay_max_abs":err,"updates":updates,"training_seconds":time.monotonic()-began,"loss_history":losses})
    lineage_path=out/"original_kd_lineage_before_calibration.json";write_json(lineage_path,lineage)
    raw_path=out/"raw_all_twelve_before_calibration_labels.npz";np.savez_compressed(raw_path,**raw); runs_path=out/"training_runs_before_calibration.json";write_json(runs_path,runs);raw_sha,runs_sha=sha(raw_path),sha(runs_path);write_json(out/"raw_complete_before_calibration_labels.json",{"status":"completed","raw_sha256":raw_sha,"runs_sha256":runs_sha,"lineage_sha256":sha(lineage_path),"config_sha256":cfg_sha,"runs":len(runs),"zero_exact_original_kd":True})
    # Calibration only after all raw/reload controls and candidates are frozen.
    recheck(cfg,args.config,cfg_sha); frozen={"item_id":raw["item_id"]}; recipes=[]
    for outer in plan["outer_splits"]:
      o=int(outer["outer"]);cal,held=[list(map(str,outer[k])) for k in ("cal_ids","held_ids")]; ycal=read_labels(cfg["labels"],cal)
      for seed in cfg["recipe"]["seeds"]:
       for arm in ARMS:
        key=f"o{o}_{arm}_seed{seed}"; p=raw[key+"_raw"]; recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]); b=apply_block_calibration_v2(p,p[:,:10],recipe)
        if arm=="zero" and not np.array_equal(b,oldpred[f"o{o}_stack7_kd_seed{seed}_binary"]):raise AssertionError("zero binary must reproduce original KD")
        frozen[key+"_binary"]=b;recipes.append({"outer":o,"seed":seed,"arm":arm,"recipe":recipe,"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)})
    frozen_path=out/"recipes_binaries_before_held_labels.npz";np.savez_compressed(frozen_path,**frozen);recipe_path=out/"calibration_recipes.json";write_json(recipe_path,recipes);frozen_sha,recipe_sha=sha(frozen_path),sha(recipe_path);write_json(out/"recipes_complete_before_held_labels.json",{"status":"completed","raw_sha256":raw_sha,"binaries_sha256":frozen_sha,"recipes_sha256":recipe_sha,"config_sha256":cfg_sha})
    # Held labels are read only once recipes/binaries are frozen.
    recheck(cfg,args.config,cfg_sha)
    for r in runs:
      if sha(r["checkpoint"])!=r["checkpoint_sha256"]:raise AssertionError("checkpoint changed")
    py=[];pf=[];pids=[];allraw={seed:{a:[] for a in ARMS} for seed in cfg["recipe"]["seeds"]};allbin={seed:{a:[] for a in ARMS} for seed in cfg["recipe"]["seeds"]};allrec={seed:{a:[] for a in ARMS} for seed in cfg["recipe"]["seeds"]};per={};comparisons=[]
    for outer in plan["outer_splits"]:
      o=int(outer["outer"]);cal,held=[list(map(str,outer[k])) for k in ("cal_ids","held_ids")];yh=read_labels(cfg["labels"],held);row={}
      for seed in cfg["recipe"]["seeds"]:
       row[str(seed)]={}
       for arm in ARMS:
        key=f"o{o}_{arm}_seed{seed}"; recipe=next(x["recipe"] for x in recipes if x["outer"]==o and x["seed"]==seed and x["arm"]==arm); p=raw[key+"_raw"][len(cal):];b=frozen[key+"_binary"][len(cal):];rec=enforce_quality_consistency(p,recipe["quality"]["alpha"],recipe["quality"]["rule"]);row[str(seed)][arm]=metrics(yh,p,b,recipe,reconciled=rec);allraw[seed][arm].append(p);allbin[seed][arm].append(b);allrec[seed][arm].append(rec)
       comparisons.append({"outer":o,"seed":seed,"comparison":"shaded-zero","score_delta":row[str(seed)]["shaded"]["score"]["score"]-row[str(seed)]["zero"]["score"]["score"],"quality_f1_delta":row[str(seed)]["shaded"]["score"]["quality_f1"]-row[str(seed)]["zero"]["score"]["quality_f1"],"weighted_defect_f1_delta":row[str(seed)]["shaded"]["score"]["artefacts_f1"]-row[str(seed)]["zero"]["score"]["artefacts_f1"]})
      per[f"o{o}"]=row;py.append(yh);pf.extend([o]*len(held));pids.extend(held)
    y=np.concatenate(py); fold=np.asarray(pf,dtype=np.int8); pos={x:i for i,x in enumerate(pids)};order=np.asarray([pos[x] for x in all_ids]); pooled={};payload=dict(raw);payload.update({k:v for k,v in frozen.items() if k!="item_id"});payload["pooled_item_id"]=np.asarray(all_ids,dtype="U36");payload["pooled_outer_fold"]=fold[order]
    for seed in cfg["recipe"]["seeds"]:
      pooled[str(seed)]={}
      for arm in ARMS:
       p=np.concatenate(allraw[seed][arm]);r=np.concatenate(allrec[seed][arm]);b=np.concatenate(allbin[seed][arm]);pooled[str(seed)][arm]=metrics(y,p,b,reconciled=r);name=f"pooled_oof_{arm}_seed{seed}";payload[name+"_raw"]=p[order];payload[name+"_reconciled"]=r[order];payload[name+"_binary"]=b[order]
      comparisons.append({"pooled_outer_held":True,"seed":seed,"comparison":"shaded-zero","score_delta":pooled[str(seed)]["shaded"]["score"]["score"]-pooled[str(seed)]["zero"]["score"]["score"],"quality_f1_delta":pooled[str(seed)]["shaded"]["score"]["quality_f1"]-pooled[str(seed)]["zero"]["score"]["quality_f1"],"weighted_defect_f1_delta":pooled[str(seed)]["shaded"]["score"]["artefacts_f1"]-pooled[str(seed)]["zero"]["score"]["artefacts_f1"],**bootstrap(y,np.concatenate(allbin[seed]["shaded"]),np.concatenate(allbin[seed]["zero"]),fold,20260910+seed)})
    pred_path=out/"predictions.npz";np.savez_compressed(pred_path,**payload);recheck(cfg,args.config,cfg_sha)
    for p,h in ((raw_path,raw_sha),(frozen_path,frozen_sha),(recipe_path,recipe_sha),*[(r["checkpoint"],r["checkpoint_sha256"]) for r in runs]):
      if sha(p)!=h:raise AssertionError("staged mutation")
    write_json(out/"results.json",{"status":"completed","fits":len(runs),"training_runs":runs,"original_kd_lineage":lineage,"per_outer":per,"pooled_outer_held":pooled,"comparisons":comparisons,"raw_sha256":raw_sha,"binaries_sha256":frozen_sha,"recipes_sha256":recipe_sha,"predictions_sha256":sha(pred_path),"config_sha256":cfg_sha,"input_sha256":cfg["input_sha256"],"seconds":time.monotonic()-started,"limitations":["The zero arm is required to replay the original Stack7-KD raw probabilities and binaries exactly; shaded-zero is the primary matched contrast.","The shaded arm is a single joint classifier over frozen SigLIP and shaded-CLIP inputs; the zero control bypasses shaded-CLIP entirely. No encoder fitting occurs.","Outer folds are reused development data, not pristine external validation."]})
if __name__=="__main__":main()
