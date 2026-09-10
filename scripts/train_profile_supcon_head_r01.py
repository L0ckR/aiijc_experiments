"""Fixed four-fit exact-profile SupCon contrast; does not launch implicitly."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.profile_supcon_head import ProfileSupConHead, exact_profile_supcon
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.tabular_pipeline import assemble, cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry

ARMS=("bce_two_forward","supcon_profile")
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def ids(path):
    x=pd.read_csv(path,dtype={"item_id":str},usecols=["item_id"])["item_id"].astype(str).tolist()
    if not x or len(x)!=len(set(x)):raise ValueError("invalid IDs "+str(path))
    return x
def read_labels(path,want):
    tab=pd.read_csv(path,dtype={"item_id":str},usecols=["item_id",*TARGET_COLUMNS]).set_index("item_id")
    if tab.index.duplicated().any() or set(want)-set(tab.index):raise ValueError("label coverage")
    x=tab.loc[want,TARGET_COLUMNS].to_numpy()
    if x.shape!=(len(want),11) or not np.isin(x,[0,1]).all():raise ValueError("non-binary labels before cast")
    return x.astype(np.int8)
def load_views(cache,id_path,want,width):
    positions=pd.Index(ids(id_path)).get_indexer(want)
    if (positions<0).any():raise ValueError("cache IDs")
    x=np.asarray(np.load(cache,mmap_mode="r")[positions],dtype=np.float32)
    if x.shape!=(len(want),6,width) or not np.isfinite(x).all():raise ValueError("cache shape/finite")
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if (n<=0).any():raise ValueError("zero cached view")
    return x/n
def fixed_orders(seed,n,epochs):
    gen=torch.Generator().manual_seed(seed)
    return [torch.randperm(n,generator=gen).numpy().astype(np.int32) for _ in range(epochs)]
def predict(model,visual,geometry,which):
    model.eval(); out=[]
    with torch.inference_mode():
        for b in which.split(64):out.append(torch.sigmoid(model(visual[b],geometry[b])).cpu().numpy())
    x=np.concatenate(out)
    if not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise ValueError("probability range")
    return x
def evaluate(y,p,b,recipe):
    recon=enforce_quality_consistency(p,recipe["quality"]["alpha"],recipe["quality"]["rule"])
    score=competition_score(y,b)
    return {"score":score,"raw_ap":average_precision_score(y,p,average=None).tolist(),"reconciled_ap":average_precision_score(y,recon,average=None).tolist(),"f1":f1_score(y,b,average=None,zero_division=0).tolist(),"tp":((y==1)&(b==1)).sum(0).astype(int).tolist(),"fp":((y==0)&(b==1)).sum(0).astype(int).tolist(),"fn":((y==1)&(b==0)).sum(0).astype(int).tolist()}
def profile_report(y,orders):
    u,c=np.unique(y,axis=0,return_counts=True); inverse=np.unique(y,axis=0,return_inverse=True)[1]
    per_order=[]
    for order in orders:
        counts=[]
        for off in range(0,len(order),64):
            batch=inverse[order[off:off+64]]
            counts.extend(((batch[:,None]==batch[None,:]).sum(1)-1).tolist())
        counts=np.asarray(counts)
        per_order.append({"mean_other_object_positives":float(counts.mean()),"anchors_without_other_object_positive_fraction":float((counts==0).mean())})
    return {"profiles":int(len(u)),"singleton_profiles":int((c==1).sum()),"counts_descending":sorted(map(int,c),reverse=True),"per_fixed_order":per_order,"note":"Counts use actual B64 batches, not the entire training cohort. SupCon always has the second dropout realization as a positive; these counts exclude it."}
def paired_ci(y,ba,bb,seed):
    rng=np.random.default_rng(seed); n=len(y); ds=[]
    for _ in range(1000):
        ix=rng.integers(0,n,n);ds.append(competition_score(y[ix],ba[ix])["score"]-competition_score(y[ix],bb[ix])["score"])
    return {"bootstrap_reps":1000,"seed":seed,"score_delta_ci95":[float(np.quantile(ds,.025)),float(np.quantile(ds,.975))]}
def validate(cfg,config_path):
    recipe=cfg["recipe"]
    expected={"epochs":40,"batch_size":64,"learning_rate":0.0005,"weight_decay":0.01,"threads":4,"interop_threads":1,"width":256,"seeds":[42,43],"arms":list(ARMS),"supcon_weight":{"bce_two_forward":0.0,"supcon_profile":0.1},"temperature":0.07,"base_temperature":0.07,"gradient_clip":5.0,"deadline_seconds":300}
    if recipe!=expected or cfg["config_path"]!=str(config_path):raise ValueError("fixed config recipe")
    needed={"scripts/train_profile_supcon_head_r01.py","src/profile_supcon_head.py","src/frozen_view_head.py","src/tabular_pipeline.py","src/block_calibration_v2.py","src/calibration_thresholds.py","src/metrics.py","src/config.py","src/nested_seven_contract.py","scripts/evaluate_dino_dense_depth_extended.py",cfg["manifest"],cfg["labels"],cfg["preprocessing"],cfg["dino_cache"],cfg["dino_ids"],cfg["siglip_cache"],cfg["siglip_ids"],*(str(Path(cfg["data_root"])/f"train_{x}.csv") for x in ("features","topology","stat_v1"))}
    if set(cfg["input_sha256"])!=needed:raise ValueError("required pin set differs")
    for p,h in cfg["input_sha256"].items():
        if sha(p)!=h:raise ValueError("pin mismatch "+p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text());validate(cfg,args.config)
    out,models=Path(cfg["output"]),Path(cfg["models"])
    if out.exists() or models.exists():raise FileExistsError("fresh output/models required")
    parts=json.loads(Path(cfg["manifest"]).read_text())["parts"]; train,cal,screen=[list(map(str,parts[n]["ids"])) for n in ("train","calibration","screen")]; all_ids=train+cal+screen
    if [len(train),len(cal),len(screen)]!=[1553,500,1021] or len(set(all_ids))!=3074:raise ValueError("manifest partition")
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    d=load_views(cfg["dino_cache"],cfg["dino_ids"],all_ids,1536);s=load_views(cfg["siglip_cache"],cfg["siglip_ids"],all_ids,2304); visual=torch.from_numpy((np.concatenate([d,s],-1)/np.sqrt(2.)).astype(np.float32))
    scaler=json.loads(Path(cfg["preprocessing"]).read_text())
    if scaler["fit_ids_sha256"]!=ids_sha256(train):raise ValueError("geometry scaler train IDs")
    geometry=torch.from_numpy(transform_geometry(cleaned_geometry(assemble(Path(cfg["data_root"]),"train")[0]),all_ids,scaler))
    if not(torch.isfinite(visual).all() and torch.isfinite(geometry).all()):raise ValueError("input finite")
    # Stage 1: train labels only.
    ytrain=read_labels(cfg["labels"],train)
    if not np.array_equal(ytrain[:,-1],(ytrain[:,:10].sum(1)==0).astype(np.int8)):raise ValueError("quality iff no defect violated")
    pos=torch.from_numpy(((len(train)-ytrain.sum(0))/np.maximum(ytrain.sum(0),1))**.5).float().clamp(.75,6)
    bce=torch.nn.BCEWithLogitsLoss(pos_weight=pos)
    out.mkdir(parents=True);models.mkdir(parents=True);start=time.monotonic(); raw={"item_id":np.asarray(cal+screen,dtype="U36")}; records=[]
    eval_ix=torch.arange(len(train),len(all_ids)); trix=torch.arange(len(train)); deadline=cfg["recipe"]["deadline_seconds"]
    for seed in cfg["recipe"]["seeds"]:
        torch.manual_seed(seed);np.random.seed(seed); proto=ProfileSupConHead(width=256);initial=copy.deepcopy(proto.state_dict()); initial_path=models/f"initial_seed{seed}.pt";torch.save(initial,initial_path)
        orders=fixed_orders(seed,len(train),40); order_path=out/f"seed{seed}_orders.npz";np.savez_compressed(order_path,**{f"epoch{i+1}":x for i,x in enumerate(orders)})
        dump(out/f"seed{seed}_profile_diagnostics_train_only.json",profile_report(ytrain,orders))
        for arm in ARMS:
            torch.manual_seed(seed);np.random.seed(seed); model=ProfileSupConHead(width=256);model.load_state_dict(initial,strict=True)
            opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40); updates=0; history=[]
            for epoch,order in enumerate(orders,1):
                model.train(); losses=[]
                for off in range(0,len(order),64):
                    ix=torch.from_numpy(order[off:off+64]); target=torch.from_numpy(ytrain[order[off:off+64]]).float();opt.zero_grad(set_to_none=True)
                    l1,z1=model.forward_with_hidden(visual[ix],geometry[ix]);l2,z2=model.forward_with_hidden(visual[ix],geometry[ix])
                    scl=exact_profile_supcon(torch.cat([z1,z2]),torch.cat([target,target]),cfg["recipe"]["temperature"],cfg["recipe"]["base_temperature"])
                    loss=(bce(l1,target)+bce(l2,target))/2 + cfg["recipe"]["supcon_weight"][arm]*scl
                    if not torch.isfinite(loss):raise FloatingPointError("loss")
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;losses.append(float(loss.detach()))
                scheduler.step();history.append(float(np.mean(losses)))
                if epoch%5==0:
                    p={"pid":os.getpid(),"seed":seed,"arm":arm,"epoch":epoch,"loss":history[-1],"successful_updates":updates,"elapsed_seconds":time.monotonic()-start,"label_stage":"train_only"};dump(out/"progress.json",p);print(json.dumps(p),flush=True)
                if time.monotonic()-start>deadline:raise TimeoutError("declared 300 second budget reached; partial artifacts preserved")
            if updates!=1000:raise AssertionError("actual update count")
            ck=models/f"{arm}_seed{seed}.pt";torch.save({"model":model.state_dict(),"seed":seed,"arm":arm,"epochs":40,"updates":updates,"training_ids":train,"calibration_ids":cal,"screen_ids":screen,"geometry_preprocessing":scaler,"initial_sha256":sha(initial_path),"orders_sha256":sha(order_path),"config_sha256":sha(args.config)},ck)
            value=predict(model,visual,geometry,eval_ix); reload=ProfileSupConHead(width=256);reload.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["model"],strict=True); replay=predict(reload,visual,geometry,eval_ix); err=float(np.abs(value-replay).max())
            if err!=0.:raise AssertionError("checkpoint raw replay")
            key=f"{arm}_seed{seed}";raw[key+"_raw"]=value;records.append({"seed":seed,"arm":arm,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"initial_sha256":sha(initial_path),"orders_sha256":sha(order_path),"training_ids_sha256":ids_sha256(train),"calibration_ids_sha256":ids_sha256(cal),"screen_ids_sha256":ids_sha256(screen),"updates":updates,"cpu_replay_max_abs":err,"loss_history":history})
    raw_path=out/"raw_all_four_before_calibration_labels.npz";np.savez_compressed(raw_path,**raw);dump(out/"training_runs_before_calibration.json",records)
    raw_manifest={"status":"completed","stage":"all_raw_before_calibration_targets","raw_sha256":sha(raw_path),"records_sha256":sha(out/"training_runs_before_calibration.json"),"config_sha256":sha(args.config),"records":records}
    dump(out/"raw_complete_before_calibration_labels.json",raw_manifest)
    # Stage 2: calibration labels only after all final raws/checkpoint replays are persisted.
    ycal=read_labels(cfg["labels"],cal); frozen={"item_id":raw["item_id"]}; recipes=[]
    for record in records:
        key=f"{record['arm']}_seed{record['seed']}"; p=raw[key+"_raw"]; recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]);frozen[key+"_binary"]=apply_block_calibration_v2(p,p[:,:10],recipe);recipes.append({"seed":record["seed"],"arm":record["arm"],"recipe":recipe})
    frozen_path=out/"recipes_binaries_before_screen_labels.npz";np.savez_compressed(frozen_path,**frozen);recipe_path=out/"calibration_recipes.json";dump(recipe_path,recipes);dump(out/"frozen_before_screen_labels.json",{"raw_sha256":sha(raw_path),"binaries_sha256":sha(frozen_path),"recipes_sha256":sha(recipe_path),"records":len(records)})
    # Stage 3: screen labels only after all recipes/binaries are frozen.
    yscreen=read_labels(cfg["labels"],screen); metrics={}; comparisons=[]
    for record in records:
        key=f"{record['arm']}_seed{record['seed']}"; recipe=next(x["recipe"] for x in recipes if x["seed"]==record["seed"] and x["arm"]==record["arm"]);metrics[key]=evaluate(yscreen,raw[key+"_raw"][len(cal):],frozen[key+"_binary"][len(cal):],recipe)
    for seed in cfg["recipe"]["seeds"]:
        a,b=metrics[f"supcon_profile_seed{seed}"],metrics[f"bce_two_forward_seed{seed}"];ba=frozen[f"supcon_profile_seed{seed}_binary"][len(cal):];bb=frozen[f"bce_two_forward_seed{seed}_binary"][len(cal):]
        comparisons.append({"seed":seed,"comparison":"supcon_profile-bce_two_forward","score_delta":a["score"]["score"]-b["score"]["score"],"quality_f1_delta":a["score"]["quality_f1"]-b["score"]["quality_f1"],"weighted_defect_f1_delta":a["score"]["artefacts_f1"]-b["score"]["artefacts_f1"],**paired_ci(yscreen,ba,bb,20260910+seed)})
    payload=dict(raw)
    if not np.array_equal(raw["item_id"],frozen["item_id"]):raise ValueError("frozen ID mismatch")
    payload.update({k:v for k,v in frozen.items() if k!="item_id"});np.savez_compressed(out/"predictions.npz",**payload)
    if sha(raw_path)!=raw_manifest["raw_sha256"] or sha(out/"training_runs_before_calibration.json")!=raw_manifest["records_sha256"]:raise AssertionError("raw or checkpoint record changed after calibration targets")
    dump(out/"results.json",{"status":"completed","fits":4,"metrics":metrics,"comparisons":comparisons,"records":records,"raw_sha256":sha(raw_path),"frozen_sha256":sha(frozen_path),"config_sha256":sha(args.config),"input_sha256":cfg["input_sha256"],"seconds":time.monotonic()-start,"protocol":"Four fixed fits. Train labels -> all raw/reloads -> calibration labels/recipes/binaries -> screen labels. Matched comparison is SupCon lambda .1 minus two-forward BCE lambda0."})
if __name__=="__main__":main()
