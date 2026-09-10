"""Outer-1 fixed-depth residual screen over the frozen original Stack7-KD head."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from scripts.train_nested_stack7_distill_r01 import cache_rows, fixed_orders, loss_for_arm, read_labels, sha, write_json, teacher_target_at_temperature
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.frozen_view_head_v2 import FrozenViewHeadV2
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256, validate_plan
from src.tabular_pipeline import assemble, cleaned_geometry
from src.layered_depth_features_r01 import FEATURE_NAMES, SECOND_INDICES

ARMS=("zero48","first48","layered48"); ROWS={"dev":1030,"cal":523,"held":1521}; OUTER=1
PARENT = Path("experiments/siglip/reports/20260910_nested_stack7_distill_r01")
PARENT_PINS = {
    str(PARENT / "config.json"): "ce6ce5596619f884dc2728432cf92f8f6561c2f8c9860052b87a4beed0e9edb3",
    str(PARENT / "output/results.json"): "70f9598d3fb957ff7e2a4b4b64a096c898354d238e8b27dd15a090f1ff73739d",
    str(PARENT / "independent_audit/results.json"): "8d037b2765237bf0227d7c2b24ebed525964b4993085edf46018c87b201b6c79",
}

class FrozenKDDepthResidual(nn.Module):
    def __init__(self, geometry_dim):
        super().__init__(); self.base=FrozenViewHeadV2(2304,geometry_dim,targets=11,width=256)
        self.residual=nn.Sequential(nn.Linear(48,64,bias=False),nn.SiLU(),nn.Linear(64,11,bias=False)); nn.init.zeros_(self.residual[2].weight)
        for p in self.base.parameters(): p.requires_grad_(False)
    def forward(self, views, geometry, depth):
        self.base.eval()
        with torch.no_grad(): base=self.base(views,geometry)
        return base+self.residual(depth)

class LabelStages:
    """Fail closed if a later label partition is reached before its artifact gate."""
    def __init__(self): self.stage=0
    def dev(self):
        if self.stage!=0: raise RuntimeError("dev label stage")
        self.stage=1
    def raw_frozen(self):
        if self.stage!=1: raise RuntimeError("raw freeze stage")
        self.stage=2
    def calibration(self):
        if self.stage!=2: raise RuntimeError("calibration label stage")
        self.stage=3
    def recipes_frozen(self):
        if self.stage!=3: raise RuntimeError("recipe freeze stage")
        self.stage=4
    def held(self):
        if self.stage!=4: raise RuntimeError("held label stage")
        self.stage=5

def _json(p): return json.loads(Path(p).read_text())
def _asha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def validate_depth48(x):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=48 or x.dtype!=np.float64 or not np.isfinite(x).all(): raise ValueError("depth48 shape/dtype")
    for v in range(6):
        a,b=x[:,8*v:8*v+4],x[:,8*v+4:8*v+8]
        if ((a[:,0]<0)|(a[:,0]>1)|(b[:,0]<0)|(b[:,0]>1)).any() or not np.all(a[:,1]<=a[:,2]) or not np.all(a[:,2]<=a[:,3]) or not np.all(b[:,1]<=b[:,2]) or not np.all(b[:,2]<=b[:,3]): raise ValueError("depth48 ordering")
        if (a[a[:,0]==0,1:]!=0).any() or (b[b[:,0]==0,1:]!=0).any() or (b[b[:,0]>0,1:]<=0).any(): raise ValueError("depth48 missing convention")

def fit_depth_standardizer(x):
    validate_depth48(x); return {"kind":"depth48_dev_standard_clip10","mean":x.mean(0,dtype=np.float64),"std":x.std(0,dtype=np.float64).clip(1e-6)}
def transform_depth(x,s):
    validate_depth48(x); mean,std=np.asarray(s.get("mean"),np.float64),np.asarray(s.get("std"),np.float64)
    if s.get("kind")!="depth48_dev_standard_clip10" or mean.shape!=(48,) or std.shape!=(48,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any(): raise ValueError("depth scaler")
    return np.clip((x-mean)/std,-10,10).astype(np.float32)
def arm_depth(x,arm):
    x=np.asarray(x,np.float32).copy()
    if x.ndim!=2 or x.shape[1]!=48: raise ValueError("depth arm shape")
    if arm=="zero48": x.fill(0)
    elif arm=="first48": x[:,np.asarray(SECOND_INDICES,dtype=np.int64)]=0
    elif arm!="layered48": raise ValueError("arm")
    return x

def _split(plan, cache):
    validate_plan(plan); outer=next((x for x in plan["outer_splits"] if int(x["outer"])==OUTER),None)
    if outer is None: raise ValueError("outer-1")
    with np.load(cache,allow_pickle=False) as z:
        if set(z.files)!={"ids","features","feature_names","pixel_counts"}: raise ValueError("depth cache keys")
        ids,features,names,pixels=z["ids"].astype(str),z["features"],z["feature_names"].astype(str),z["pixel_counts"]
    if ids.shape!=(3074,) or len(set(ids.tolist()))!=3074 or tuple(names.tolist())!=tuple(FEATURE_NAMES) or pixels.shape!=(3074,6,2) or not np.issubdtype(pixels.dtype,np.integer): raise ValueError("depth cache schema")
    validate_depth48(features); present=set(ids.tolist()); part={r:[str(i) for i in outer[f"{r}_ids"] if str(i) in present] for r in ROWS}; combined=part["dev"]+part["cal"]+part["held"]
    if {r:len(part[r]) for r in ROWS}!=ROWS or len(set(combined))!=3074 or set(combined)!=present: raise ValueError("outer-1 intersection")
    loc={i:n for n,i in enumerate(ids.tolist())}; return outer,part,combined,np.asarray(features[[loc[i] for i in combined]],np.float64)

def _teacher(path,dev):
    with np.load(path,allow_pickle=False) as z:
        ids,p,t=z["o1_item_id"].astype(str),z["o1_teacher_probability"],z["o1_teacher_target_t2"]
    if ids.shape!=(4025,) or p.shape!=(4025,11) or p.dtype!=np.float64 or t.shape!=(4025,11) or t.dtype!=np.float32 or not np.isfinite(p).all() or not np.isfinite(t).all(): raise ValueError("teacher schema")
    loc={i:n for n,i in enumerate(ids.tolist())}
    try: take=np.asarray([loc[i] for i in dev],np.int64)
    except KeyError as e: raise ValueError("teacher coverage") from e
    return np.asarray(t[take],np.float32),take

def _old_raw(path,wanted,seed):
    with np.load(path,allow_pickle=False) as z: ids,x=z["o1_item_id"].astype(str),z[f"o1_stack7_kd_seed{seed}_raw"]
    if ids.shape!=(4939,) or x.shape!=(4939,11) or x.dtype!=np.float64 or not np.isfinite(x).all(): raise ValueError("old raw schema")
    loc={i:n for n,i in enumerate(ids.tolist())}
    try:return np.asarray(x[[loc[i] for i in wanted]],np.float64)
    except KeyError as e:raise ValueError("old raw coverage") from e
def _old_full_raw(path,seed):
    with np.load(path,allow_pickle=False) as z: ids,x=z["o1_item_id"].astype(str),z[f"o1_stack7_kd_seed{seed}_raw"]
    if ids.shape!=(4939,) or x.shape!=(4939,11) or x.dtype!=np.float64 or not np.isfinite(x).all(): raise ValueError("old full raw schema")
    return ids,np.asarray(x,np.float64)

def _base_checkpoint(path,seed,outer):
    x=torch.load(path,map_location="cpu",weights_only=False); dev,cal,held=([str(i) for i in outer[f"{r}_ids"]] for r in ("dev","cal","held"))
    expected={"outer":1,"seed":seed,"arm":"stack7_kd","epochs":40,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)}
    if any(x.get(k)!=v for k,v in expected.items()): raise ValueError("base lineage")
    return x

def validate_parent(c, outer, bases):
    for path, digest in PARENT_PINS.items():
        if c["input_sha256"].get(path) != digest or sha(path) != digest:
            raise ValueError("Historical parent pin changed: " + path)
    result = _json(PARENT / "output/results.json")
    parent_config_hash = PARENT_PINS[str(PARENT / "config.json")]
    if result["status"] != "completed" or result["config_sha256"] != parent_config_hash:
        raise ValueError("Parent completion/config")
    audit = _json(PARENT / "independent_audit/results.json")
    if audit.get("status") != "passed" or audit.get("teacher_outer_reconstructions") != 3 or audit.get("all_twelve_raw_exact") is not True or audit.get("all_twelve_binary_exact") is not True:
        raise ValueError("Parent independent audit incomplete")
    if c["old_predictions"] != str(PARENT / "output/raw_all_twelve_before_calibration_labels.npz"):
        raise ValueError("Use directly parent-result-bound raw stage")
    if sha(c["old_predictions"]) != result["raw_sha256"]:
        raise ValueError("Parent raw stage changed")
    teacher_hash = sha(c["teacher_inputs"])
    if teacher_hash != result["teacher"]["teacher_inputs_sha256"]:
        raise ValueError("Parent teacher changed")
    parent_config = _json(PARENT / "config.json")
    for path in (c["splits"], c["labels"], c["siglip_cache"], c["siglip_ids"],
                 c["data_root"]+"/train_features.csv", c["data_root"]+"/train_topology.csv", c["data_root"]+"/train_stat_v1.csv"):
        if c["input_sha256"][path] != parent_config["input_sha256"][path]:
            raise ValueError("Parent feature/split input changed: " + path)
    with np.load(c["teacher_inputs"], allow_pickle=False) as z:
        if z["o1_item_id"].astype(str).tolist() != outer["dev_ids"]:
            raise ValueError("Teacher IDs differ from full outer1 dev")
        if not np.array_equal(z["o1_teacher_target_t2"], teacher_target_at_temperature(z["o1_teacher_probability"], 2.0)):
            raise ValueError("Teacher T2 relation")
    for seed, base in bases.items():
        records = [r for r in result["training_runs"] if r["outer"] == 1 and r["seed"] == seed and r["arm"] == "stack7_kd"]
        if len(records) != 1 or records[0]["checkpoint"] != c["base_checkpoints"][str(seed)] or records[0]["checkpoint_sha256"] != sha(c["base_checkpoints"][str(seed)]):
            raise ValueError("Original parent checkpoint binding")
        if base["updates"] != 2520 or base["config_sha256"] != parent_config_hash or base["teacher_inputs_sha256"] != teacher_hash:
            raise ValueError("Parent training provenance")
        if base["geometry_fit_ids_sha256"] != ids_sha256(outer["dev_ids"]) or base["geometry_preprocessing"]["fit_ids_sha256"] != ids_sha256(outer["dev_ids"]):
            raise ValueError("Parent geometry fit IDs")

def base_geometry(root,ids,scaler):
    cols=list(scaler.get("columns",[]));median=np.asarray(scaler.get("median"),np.float32);mean=np.asarray(scaler.get("mean"),np.float32);std=np.asarray(scaler.get("std"),np.float32)
    if scaler.get("kind")!="all_cleaned_fit_only" or not cols or median.shape!=mean.shape or mean.shape!=std.shape or mean.shape!=(len(cols),) or (std<=0).any() or not np.isfinite(median).all() or not np.isfinite(mean).all() or not np.isfinite(std).all(): raise ValueError("base scaler")
    f=cleaned_geometry(assemble(Path(root),"train")[0]).loc[ids,cols].replace([np.inf,-np.inf],np.nan).astype(float).fillna(pd.Series(median,index=cols)).astype(np.float32)
    x=np.clip((f.to_numpy(np.float32)-mean)/std,-10,10).astype(np.float32)
    if not np.isfinite(x).all():raise ValueError("geometry")
    return x

def validate_config(c,path):
    recipe={"epochs":40,"batch_size":64,"learning_rate":0.0005,"weight_decay":0.01,"threads":4,"interop_threads":1,"width":256,"seeds":[42,43],"arms":list(ARMS),"temperature":2.0,"hard_weight":0.5,"soft_weight":0.5,"gradient_clip":5.0,"bootstrap_replicates":2000,"bootstrap_seed":20260910}
    fields={"id","config_path","output","models","labels","data_root","siglip_cache","siglip_ids","intersection_cache","depth_cache","splits","teacher_inputs","old_predictions","base_checkpoints","recipe","input_sha256"}
    if set(c)!=fields or c["id"]!="20260910_layered_depth_kd_screen_r01" or c["config_path"]!=str(path) or c["recipe"]!=recipe or set(c["base_checkpoints"])!={"42","43"}:raise ValueError("config schema")
    needed={"scripts/train_layered_depth_kd_screen_r01.py","scripts/train_nested_stack7_distill_r01.py","src/layered_depth_features_r01.py","src/frozen_view_head_v2.py","src/frozen_view_head.py","src/tabular_pipeline.py","src/block_calibration_v2.py","src/calibration_thresholds.py","src/metrics.py","src/config.py","src/nested_seven_contract.py",c["labels"],c["siglip_cache"],c["siglip_ids"],c["intersection_cache"],c["splits"],c["teacher_inputs"],c["old_predictions"],c["base_checkpoints"]["42"],c["base_checkpoints"]["43"],c["data_root"]+"/train_features.csv",c["data_root"]+"/train_topology.csv",c["data_root"]+"/train_stat_v1.csv"}
    needed.update({c["depth_cache"], "src/stat_features.py", "tests/test_layered_depth_kd_screen_r01.py", *PARENT_PINS})
    if set(c["input_sha256"])!=needed:raise ValueError("static pin set")
    for p,h in c["input_sha256"].items():
        if not isinstance(h,str) or len(h)!=64 or sha(p)!=h:raise ValueError("input drift "+p)

def preloaded(c):
    plan=_json(c["splits"]);outer,part,combined,depth=_split(plan,c["depth_cache"]);teacher,take=_teacher(c["teacher_inputs"],part["dev"]);views=cache_rows(c["siglip_cache"],c["siglip_ids"],combined)
    if views.shape!=(3074,6,2304):raise ValueError("SigLIP rows")
    bases={s:_base_checkpoint(c["base_checkpoints"][str(s)],s,outer) for s in c["recipe"]["seeds"]};old={s:_old_raw(c["old_predictions"],part["cal"]+part["held"],s) for s in c["recipe"]["seeds"]}
    with np.load(c["intersection_cache"], allow_pickle=False) as z, np.load(c["depth_cache"], allow_pickle=False) as d:
        if not np.array_equal(z["ids"].astype(str), d["ids"].astype(str)):
            raise ValueError("Depth cohort/order differs from original3074 cache")
    validate_parent(c, outer, bases)
    return {"outer":outer,"part":part,"combined":combined,"depth":depth,"teacher":teacher,"take":take,"views":views,"bases":bases,"old":old}
def preflight(c,path):
    validate_config(c,path);x=preloaded(c);return {"status":"preflight_passed","labels_parsed":False,"models_created":False,"rows":{r:len(x["part"][r]) for r in ROWS},"depth_shape":list(x["depth"].shape),"siglip_shape":list(x["views"].shape),"teacher_shape":list(x["teacher"].shape),"selected_ids_sha256":ids_sha256(x["combined"]),"teacher_indices_sha256":_asha(x["take"]),"depth_cache_sha256":sha(c["depth_cache"])}

def logits(model,views,geo,depth,batch=64):
    out=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(views),batch):
            sl=slice(i,i+batch);out.append(model(torch.from_numpy(np.array(views[sl],np.float32,copy=True)),torch.from_numpy(np.array(geo[sl],np.float32,copy=True)),torch.from_numpy(np.array(depth[sl],np.float32,copy=True))).numpy())
    x=np.concatenate(out).astype(np.float32)
    if x.shape!=(len(views),11) or not np.isfinite(x).all():raise ValueError("logits")
    return x
def residual_logits(model,depth,batch=64):
    out=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(depth),batch): out.append(model.residual(torch.from_numpy(np.array(depth[i:i+batch],np.float32,copy=True))).numpy())
    x=np.concatenate(out).astype(np.float32)
    if x.shape!=(len(depth),11) or not np.isfinite(x).all():raise ValueError("residual logits")
    return x
def probability(x):
    x=np.asarray(x,np.float32)
    return np.concatenate([torch.sigmoid(torch.from_numpy(x[i:i+64])).numpy() for i in range(0,len(x),64)]).astype(np.float64)

def selected_probability(selected_logits, full_base_logits, parent_positions):
    """Preserve original sigmoid batch/tail arithmetic for the exact-zero control."""
    positions=np.asarray(parent_positions,np.int64)
    if selected_logits.shape != (len(positions),11) or len(set(positions.tolist()))!=len(positions) or (positions<0).any() or (positions>=len(full_base_logits)).any():
        raise ValueError("Selected parent positions")
    full=np.array(full_base_logits,np.float32,copy=True)
    full[positions]=selected_logits
    return probability(full)[positions]
def metric(y,p,b,r):
    q=enforce_quality_consistency(p,r["quality"]["alpha"],r["quality"]["rule"]);return {"score":competition_score(y,b),"raw_ap":average_precision_score(y,p,average=None).tolist(),"reconciled_ap":average_precision_score(y,q,average=None).tolist(),"f1":f1_score(y,b,average=None,zero_division=0).tolist(),"tp":((y==1)&(b==1)).sum(0).astype(int).tolist(),"fp":((y==0)&(b==1)).sum(0).astype(int).tolist(),"fn":((y==1)&(b==0)).sum(0).astype(int).tolist()}
def bootstrap(y,a,b,seed,reps):
    g=np.random.default_rng(seed);v=[]
    for _ in range(reps):
        k=g.integers(0,len(y),len(y),endpoint=False);v.append(competition_score(y[k],a[k])["score"]-competition_score(y[k],b[k])["score"])
    return {"bootstrap_reps":reps,"bootstrap_seed":seed,"score_delta_ci95":np.quantile(v,[.025,.975]).tolist()}
def recheck(c,path,h,depth_hash):
    if sha(path)!=h:raise ValueError("config TOCTOU")
    if sha(c["depth_cache"])!=depth_hash:raise ValueError("depth cache TOCTOU")
    validate_config(c,path)

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--preflight",action="store_true");a=p.parse_args();config_bytes=a.config.read_bytes();c=json.loads(config_bytes)
    if a.preflight:
        result=preflight(c,a.config)
        if sha(a.config)!=hashlib.sha256(config_bytes).hexdigest():raise ValueError("Preflight config drift")
        print(json.dumps(result,indent=2));return
    validate_config(c,a.config);cfg_sha=hashlib.sha256(config_bytes).hexdigest();x=preloaded(c);depth_sha=sha(c["depth_cache"]);out,models=Path(c["output"]),Path(c["models"])
    if out.exists() or models.exists():raise FileExistsError("fresh output/models")
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);out.mkdir(parents=True);models.mkdir(parents=True);started=time.monotonic();dev,cal,held=x["part"]["dev"],x["part"]["cal"],x["part"]["held"]
    map_path=out/"maps_before_labels.npz";np.savez_compressed(map_path,dev_id=np.asarray(dev,dtype="U36"),cal_id=np.asarray(cal,dtype="U36"),held_id=np.asarray(held,dtype="U36"),teacher_indices=x["take"]);prov=preflight(c,a.config);prov.update({"config_sha256":cfg_sha,"maps_sha256":sha(map_path),"input_sha256":c["input_sha256"],"base_note":"Frozen full outer-1 Stack7-KD base: 4025 base-dev; residual: selected 1030 dev."});write_json(out/"input_provenance_before_labels.json",prov)
    # Replay base in its full original outer-1 batch schedules before parsing any labels.
    full_dev=[str(i) for i in x["outer"]["dev_ids"]];full_ch=[str(i) for i in x["outer"]["cal_ids"]+x["outer"]["held_ids"]]
    dev_loc={item:i for i,item in enumerate(full_dev)};ch_loc={item:i for i,item in enumerate(full_ch)};base_selected={};selected_geometry={};base_artifact={"selected_item_id":np.asarray(x["combined"],dtype="U36"),"full_dev_item_id":np.asarray(full_dev,dtype="U36"),"full_calheld_item_id":np.asarray(full_ch,dtype="U36")}
    selected_ch_positions=np.asarray([ch_loc[i] for i in cal+held],np.int64)
    for seed in c["recipe"]["seeds"]:
        base=x["bases"][seed];gd=base_geometry(c["data_root"],full_dev,base["geometry_preprocessing"]);gc=base_geometry(c["data_root"],full_ch,base["geometry_preprocessing"]);m0=FrozenKDDepthResidual(gd.shape[1]);m0.base.load_state_dict(base["model"],strict=True);zd=logits(m0,cache_rows(c["siglip_cache"],c["siglip_ids"],full_dev),gd,np.zeros((len(full_dev),48),np.float32));zc=logits(m0,cache_rows(c["siglip_cache"],c["siglip_ids"],full_ch),gc,np.zeros((len(full_ch),48),np.float32));old_ids,old_full=_old_full_raw(c["old_predictions"],seed)
        if old_ids.tolist()!=full_ch or not np.array_equal(probability(zc),old_full):raise AssertionError("full original calheld base replay")
        use=np.concatenate((np.asarray([dev_loc[i] for i in dev]),len(full_dev)+np.asarray([ch_loc[i] for i in cal+held])))
        base_selected[seed]=np.concatenate((zd,zc))[use];selected_geometry[seed]=np.concatenate((gd,gc))[use]
        base_artifact[f"seed{seed}_selected_logits"]=base_selected[seed];base_artifact[f"seed{seed}_full_dev_logits"]=zd;base_artifact[f"seed{seed}_full_calheld_logits"]=zc
    base_path=out/"base_logits_before_labels.npz";np.savez_compressed(base_path,**base_artifact);baseh=sha(base_path)
    # Stage 1: dev labels only; base parameters remain eval/no_grad/requires_grad=False.
    stages=LabelStages();stages.dev();y=read_labels(c["labels"],dev);scaler=fit_depth_standardizer(x["depth"][:len(dev)]);depth=transform_depth(x["depth"],scaler);inputs={arm:arm_depth(depth,arm) for arm in ARMS};pos=torch.from_numpy(np.sqrt((len(y)-y.sum(0))/np.maximum(y.sum(0),1)).clip(.75,6).astype(np.float32));bce=torch.nn.BCEWithLogitsLoss(pos_weight=pos);raw={"item_id":np.asarray(cal+held,dtype="U36")};rawlog={"item_id":raw["item_id"]};runs=[]
    for seed in c["recipe"]["seeds"]:
        base=x["bases"][seed];geo=selected_geometry[seed];orders=fixed_orders(seed,len(dev),40);op=out/f"seed{seed}_orders.npz";np.savez_compressed(op,**{f"epoch{i+1}":o for i,o in enumerate(orders)});torch.manual_seed(seed);proto=FrozenKDDepthResidual(geo.shape[1]);init=copy.deepcopy(proto.residual.state_dict());ip=models/f"residual_initial_seed{seed}.pt";torch.save(init,ip)
        for arm in ARMS:
            m=FrozenKDDepthResidual(geo.shape[1]);m.base.load_state_dict(base["model"],strict=True);m.residual.load_state_dict(init,strict=True);opt=torch.optim.AdamW(m.residual.parameters(),lr=.0005,weight_decay=.01);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40);losses=[];updates=0;beg=time.monotonic()
            for epoch,o in enumerate(orders,1):
                m.train();m.base.eval();ls=[]
                for i in range(0,len(o),64):
                    k=o[i:i+64];z=torch.from_numpy(base_selected[seed][k])+m.residual(torch.from_numpy(inputs[arm][k]));loss=loss_for_arm(z,torch.from_numpy(y[k]).float(),torch.from_numpy(x["teacher"][k]),bce,"stack7_kd",2.)
                    if not torch.isfinite(loss):raise FloatingPointError("loss")
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.residual.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;ls.append(float(loss.detach()))
                sch.step();losses.append(float(np.mean(ls)))
                if epoch%5==0:write_json(out/"progress.json",{"pid":os.getpid(),"seed":seed,"arm":arm,"epoch":epoch,"loss":losses[-1],"successful_updates":updates,"label_stage":"dev_only","elapsed_seconds":time.monotonic()-started})
            if updates!=40*((len(dev)+63)//64):raise AssertionError("updates")
            ck=models/f"{arm}_residual_seed{seed}.pt";torch.save({"base_checkpoint":c["base_checkpoints"][str(seed)],"base_checkpoint_sha256":sha(c["base_checkpoints"][str(seed)]),"residual":m.residual.state_dict(),"seed":seed,"arm":arm,"epochs":40,"updates":updates,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"base_geometry_preprocessing":base["geometry_preprocessing"],"depth_preprocessing":scaler,"initial_sha256":sha(ip),"orders_sha256":sha(op),"teacher_inputs_sha256":sha(c["teacher_inputs"]),"config_sha256":cfg_sha},ck)
            residual=residual_logits(m,inputs[arm]);rr=FrozenKDDepthResidual(geo.shape[1]);rr.base.load_state_dict(base["model"],strict=True);rr.residual.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["residual"],strict=True)
            if not np.array_equal(residual,residual_logits(rr,inputs[arm])):raise AssertionError("residual reload")
            z=base_selected[seed][len(dev):]+residual[len(dev):];q=selected_probability(z,base_artifact[f"seed{seed}_full_calheld_logits"],selected_ch_positions)
            if arm=="zero48" and (not np.array_equal(residual,np.zeros_like(residual)) or not np.array_equal(q,x["old"][seed])):raise AssertionError("zero raw exact parent")
            raw[f"{arm}_seed{seed}_raw"]=q;rawlog[f"{arm}_seed{seed}_logits"]=z;runs.append({"seed":seed,"arm":arm,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"base_checkpoint":c["base_checkpoints"][str(seed)],"base_checkpoint_sha256":sha(c["base_checkpoints"][str(seed)]),"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"initial_sha256":sha(ip),"orders_sha256":sha(op),"updates":updates,"cpu_replay_logits_exact":True,"training_seconds":time.monotonic()-beg,"loss_history":losses})
    rp=out/"raw_all_six_before_calibration_labels.npz";lp=out/"raw_logits_all_six_before_calibration_labels.npz";runp=out/"training_runs_before_calibration.json";np.savez_compressed(rp,**raw);np.savez_compressed(lp,**rawlog);write_json(runp,runs);rh,lh,uh=sha(rp),sha(lp),sha(runp);write_json(out/"raw_complete_before_calibration_labels.json",{"status":"completed","raw_sha256":rh,"raw_logits_sha256":lh,"runs_sha256":uh,"base_logits_sha256":baseh,"fits":6,"zero_exact_parent_raw":True,"depth_cache_sha256":depth_sha,"config_sha256":cfg_sha});stages.raw_frozen()
    # Stage 2: calibration labels are read only after all six raw/reload checks freeze.
    recheck(c,a.config,cfg_sha,depth_sha);stages.calibration();yc=read_labels(c["labels"],cal);binary={"item_id":raw["item_id"]};recipes=[]
    for seed in c["recipe"]["seeds"]:
        for arm in ARMS:
            q=raw[f"{arm}_seed{seed}_raw"];r=fit_block_calibration_v2(yc,q[:len(cal)],q[:len(cal),:10]);binary[f"{arm}_seed{seed}_binary"]=apply_block_calibration_v2(q,q[:,:10],r);recipes.append({"seed":seed,"arm":arm,"recipe":r,"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)})
    bp=out/"recipes_binaries_before_held_labels.npz";cp=out/"calibration_recipes.json";np.savez_compressed(bp,**binary);write_json(cp,recipes);bh,ch=sha(bp),sha(cp);write_json(out/"recipes_complete_before_held_labels.json",{"status":"completed","raw_sha256":rh,"binaries_sha256":bh,"recipes_sha256":ch,"config_sha256":cfg_sha});stages.recipes_frozen()
    # Stage 3: held labels only after every calibration recipe/binary exists.
    recheck(c,a.config,cfg_sha,depth_sha);stages.held();yh=read_labels(c["labels"],held);scores={};comp=[]
    for seed in c["recipe"]["seeds"]:
        scores[str(seed)]={}
        for arm in ARMS:
            r=next(x["recipe"] for x in recipes if x["seed"]==seed and x["arm"]==arm);scores[str(seed)][arm]=metric(yh,raw[f"{arm}_seed{seed}_raw"][len(cal):],binary[f"{arm}_seed{seed}_binary"][len(cal):],r)
        for base,off in (("first48",0),("zero48",1)):
            a0,b0=scores[str(seed)]["layered48"],scores[str(seed)][base];comp.append({"seed":seed,"comparison":f"layered48-{base}","score_delta":a0["score"]["score"]-b0["score"]["score"],"quality_f1_delta":a0["score"]["quality_f1"]-b0["score"]["quality_f1"],"weighted_defect_f1_delta":a0["score"]["artefacts_f1"]-b0["score"]["artefacts_f1"],**bootstrap(yh,binary[f"layered48_seed{seed}_binary"][len(cal):],binary[f"{base}_seed{seed}_binary"][len(cal):],20260910+seed*10+off,2000)})
    np.savez_compressed(out/"predictions.npz",**raw,**{k:v for k,v in binary.items() if k!="item_id"},**{k:v for k,v in rawlog.items() if k!="item_id"});recheck(c,a.config,cfg_sha,depth_sha)
    for p,h in ((base_path,baseh),(rp,rh),(lp,lh),(runp,uh),(bp,bh),(cp,ch)):
        if sha(p)!=h:raise AssertionError("staged drift")
    for r in runs:
        if sha(r["checkpoint"])!=r["checkpoint_sha256"]:raise AssertionError("checkpoint drift")
    write_json(out/"results.json",{"status":"completed","fits":6,"rows":ROWS,"metrics":scores,"comparisons":comp,"raw_sha256":rh,"raw_logits_sha256":lh,"binaries_sha256":bh,"recipes_sha256":ch,"config_sha256":cfg_sha,"input_sha256":c["input_sha256"],"seconds":time.monotonic()-started,"limitations":["Single reused outer-1 screen; no OOF, submission, or leaderboard claim.","Frozen base used 4025 dev rows; only residual fitting used selected 1030 dev rows."]})

if __name__=="__main__":main()
