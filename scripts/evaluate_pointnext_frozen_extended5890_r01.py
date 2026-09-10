"""Frozen six-checkpoint PointNeXt evaluation on the canonical 5890-ID complement."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.block_calibration_v2 import apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.pointnext_local_residual_head import PointNeXtLocalResidualHead
from src.tabular_pipeline import assemble, cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry

ARMS=("zero","mean","local"); SEEDS=(42,43)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def freeze_manifest(out,ids,records,cfg,config_path):
    """Persist the evidence for fixed predictions before opening target columns."""
    files=("raw_all_six_before_labels.npz","binaries_all_six_before_labels.npz","frozen_records_before_labels.json")
    frozen={"status":"completed","stage":"all_predictions_before_targets","rows":len(ids),
            "ordered_ids_sha256":ids_sha256(ids),"files_sha256":{name:sha(out/name) for name in files},
            "config_sha256":sha(config_path),"source_preprocessing_sha256":sha(cfg["source_preprocessing"]),
            "source_recipes_sha256":sha(cfg["source_recipes"]),"records":records}
    write(out/"prediction_complete_before_labels.json",frozen)
    return frozen
def read_ids(p):
    x=pd.read_csv(p,dtype={"item_id":str},usecols=["item_id"])["item_id"].astype(str).tolist()
    if not x or len(x)!=len(set(x)):raise ValueError("ID uniqueness: "+str(p))
    return x
def cache_rows(cache,cache_ids,ids,width):
    loc=pd.Index(read_ids(cache_ids)).get_indexer(ids)
    if (loc<0).any():raise ValueError("visual ID coverage")
    x=np.asarray(np.load(cache,mmap_mode="r")[loc],dtype=np.float32)
    if x.shape!=(len(ids),6,width) or not np.isfinite(x).all():raise ValueError("visual shape/finite")
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if (n<=0).any():raise ValueError("visual norm")
    return x/n
def required_point_paths(root):
    return [str(root/f"{x}.npy") for x in ("local","positions","global","mask")]+[str(root/"ids.csv"),str(root/"complete.json")]
def load_point_root(root,source_ids,select_ids,complete_sha,artifact_sha):
    root=Path(root); complete=root/"complete.json"
    if complete_sha is None or artifact_sha is None:raise RuntimeError("Point cache completion/artifact SHA pins required")
    paths=required_point_paths(root)
    if set(artifact_sha)!=set(paths) or sha(complete)!=complete_sha:raise ValueError("point complete pin")
    for p in paths:
        if sha(p)!=artifact_sha[p]:raise ValueError("point artifact pin "+p)
    meta=json.loads(complete.read_text())
    if not meta.get("complete") or meta.get("labels_read") is not False or meta.get("rows")!=len(source_ids):raise ValueError("point completion schema")
    actual_ids=read_ids(root/"ids.csv")
    if actual_ids!=source_ids:raise ValueError("point source ID order")
    loc=pd.Index(source_ids).get_indexer(select_ids)
    if (loc<0).any():raise ValueError("point selected ID coverage")
    out={k:np.asarray(np.load(root/f"{k}.npy",mmap_mode="r")[loc],dtype=(bool if k=="mask" else np.float32)) for k in ("local","positions","global","mask")}
    if out["local"].shape!=(len(select_ids),64,1024) or out["positions"].shape!=(len(select_ids),64,3) or out["global"].shape!=(len(select_ids),1024) or out["mask"].shape!=(len(select_ids),64):raise ValueError("point shape")
    if not(out["mask"].any(1).all() and np.isfinite(out["local"]).all() and np.isfinite(out["positions"]).all() and np.isfinite(out["global"]).all()):raise ValueError("point finite/mask")
    return out,meta
def apply_saved(x,state):
    median=np.asarray(state["median"],np.float32);mean=np.asarray(state["mean"],np.float32);std=np.asarray(state["std"],np.float32)
    if median.shape!=x.shape[-1:] or mean.shape!=median.shape or std.shape!=median.shape or not np.isfinite(std).all() or (std<=0).any():raise ValueError("saved affine state")
    return ((np.where(np.isfinite(x),x,median)-mean)/std).astype(np.float32)
def normalize_saved(points,point_scaler):
    local=apply_saved(points["local"],point_scaler["local"]); xyz=apply_saved(points["positions"],point_scaler["xyz"]); global_=apply_saved(points["global"],point_scaler["native_global"]);mask=points["mask"]
    count=mask.sum(1,keepdims=True).clip(min=1).astype(np.float32);mean=(local*mask[...,None]).sum(1,keepdims=True)/count[...,None]
    if not(np.isfinite(local).all() and np.isfinite(xyz).all() and np.isfinite(global_).all()):raise ValueError("saved affine finite")
    return local,np.broadcast_to(mean,local.shape).copy(),xyz,global_,mask
def args_for(t,arm,ix):return(t["views"][ix],t["geometry"][ix],t["mean"][ix] if arm=="mean" else t["local"][ix],t["xyz"][ix],t["global"][ix],t["mask"][ix],arm!="zero")
def predict(model,t,arm):
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(t["views"]),64):out.append(torch.sigmoid(model(*args_for(t,arm,torch.arange(start,min(start+64,len(t["views"])))))).cpu().numpy())
    p=np.concatenate(out)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("probability finite/range")
    return p.astype(np.float32)
def labels(path,ids):
    tab=pd.read_csv(path,dtype={"item_id":str},usecols=["item_id",*TARGET_COLUMNS]).set_index("item_id")
    if tab.index.duplicated().any() or any(x not in tab.index for x in ids):raise ValueError("extended label IDs")
    y=tab.loc[ids,TARGET_COLUMNS].to_numpy()
    if y.shape!=(len(ids),11) or not np.isin(y,[0,1]).all():raise ValueError("binary labels")
    return y.astype(np.int8)
def metrics(y,p,b,recipe):
    recon=enforce_quality_consistency(p,recipe["quality"]["alpha"],recipe["quality"]["rule"])
    return {"score":competition_score(y,b),"raw_ap":average_precision_score(y,p,average=None).tolist(),"reconciled_ap":average_precision_score(y,recon,average=None).tolist(),"label_f1":f1_score(y,b,average=None,zero_division=0).tolist(),"tp":((y==1)&(b==1)).sum(0).astype(int).tolist(),"fp":((y==0)&(b==1)).sum(0).astype(int).tolist(),"fn":((y==1)&(b==0)).sum(0).astype(int).tolist()}
def check(cfg,path):
    if cfg["config_path"]!=str(path) or cfg["seeds"]!=list(SEEDS) or cfg["arms"]!=list(ARMS) or cfg["threads"]!=4 or cfg["batch_size"]!=64:raise ValueError("fixed evaluator recipe")
    required={"scripts/evaluate_pointnext_frozen_extended5890_r01.py","src/pointnext_local_residual_head.py","src/frozen_view_head.py","src/block_calibration_v2.py","src/metrics.py","src/config.py","src/nested_seven_contract.py","src/tabular_pipeline.py","scripts/evaluate_dino_dense_depth_extended.py",cfg["manifest"],cfg["labels"],cfg["source_config"],cfg["source_predictions"],cfg["source_preprocessing"],cfg["source_recipes"],cfg["dino_cache"],cfg["dino_ids"],cfg["siglip_cache"],cfg["siglip_ids"],cfg["extended_point_source_config"],*(str(Path(cfg["data_root"])/f"train_{x}.csv") for x in ("features","topology","stat_v1")),*(str(Path(cfg["models"])/f"{a}_seed{s}.pt") for s in SEEDS for a in ARMS)}
    if not required.issubset(cfg["input_sha256"]):raise ValueError("missing static pins")
    for p,h in cfg["input_sha256"].items():
        if sha(p)!=h:raise ValueError("changed static pin "+p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());check(cfg,args.config)
    out=Path(cfg["output"])
    if out.exists():raise FileExistsError("fresh output required")
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    parts=json.loads(Path(cfg["manifest"]).read_text())["parts"];train,cal,screen=[list(map(str,parts[k]["ids"])) for k in ("train","calibration","screen")];known=train+cal+screen;replay_ids=cal[:64]
    all_train=read_ids(cfg["labels"]);extended=[x for x in all_train if x not in set(known)]
    if [len(train),len(cal),len(screen)]!=[1553,500,1021] or len(all_train)!=8964 or len(extended)!=5890 or len(set(known+extended))!=8964:raise ValueError("canonical complement")
    old_cfg=json.loads(Path(cfg["source_config"]).read_text()); old_paths=old_cfg["point_artifacts_sha256"]
    old,_=load_point_root(old_cfg["point_root"],known,replay_ids,old_paths[str(Path(old_cfg["point_root"])/"complete.json")],{p:old_paths[p] for p in required_point_paths(Path(old_cfg["point_root"]))})
    new,_=load_point_root(cfg["extended_point_root"],extended,extended,cfg.get("extended_point_complete_sha256"),cfg.get("extended_point_artifacts_sha256"))
    points={k:np.concatenate([old[k],new[k]],0) for k in old}
    ids=replay_ids+extended
    dino=cache_rows(cfg["dino_cache"],cfg["dino_ids"],ids,1536);sig=cache_rows(cfg["siglip_cache"],cfg["siglip_ids"],ids,2304);views=np.concatenate([dino,sig],-1)/np.sqrt(2.)
    prep=json.loads(Path(cfg["source_preprocessing"]).read_text());point_state=prep["point"];geom_state=prep["geometry"]
    if point_state["fit_ids_sha256"]!=ids_sha256(train) or geom_state["fit_ids_sha256"]!=ids_sha256(train):raise ValueError("saved train1553 scaler identity")
    frame=cleaned_geometry(assemble(Path(cfg["data_root"]),"train")[0]);geometry=transform_geometry(frame,ids,geom_state);local,mean,xyz,global_,mask=normalize_saved(points,point_state)
    t={"views":torch.from_numpy(views.astype(np.float32)),"geometry":torch.from_numpy(geometry),"local":torch.from_numpy(local),"mean":torch.from_numpy(mean),"xyz":torch.from_numpy(xyz),"global":torch.from_numpy(global_),"mask":torch.from_numpy(mask)}
    with np.load(cfg["source_predictions"],allow_pickle=False) as z:prior={k:z[k].copy() for k in z.files}
    if prior["item_id"].astype(str).tolist()[:64]!=replay_ids:raise ValueError("prior first64 calibration ID order")
    recipes=json.loads(Path(cfg["source_recipes"]).read_text());recipe_map={(int(x["seed"]),x["arm"]):x["recipe"] for x in recipes}
    if set(recipe_map)!={(s,a) for s in SEEDS for a in ARMS}:raise ValueError("six fixed recipes")
    out.mkdir(parents=True);start=time.monotonic();raw={"item_id":np.asarray(extended,dtype="U36")};frozen={"item_id":np.asarray(extended,dtype="U36")};records=[]
    for seed in SEEDS:
        for arm in ARMS:
            ck=Path(cfg["models"])/f"{arm}_seed{seed}.pt";state=torch.load(ck,map_location="cpu",weights_only=False)
            if state.get("seed")!=seed or state.get("arm")!=arm or state.get("epochs")!=40 or state.get("training_ids")!=train or state.get("calibration_ids")!=cal or state.get("screen_ids")!=screen:raise ValueError("saved checkpoint lineage")
            if state.get("geometry_preprocessing")!=geom_state or state.get("point_preprocessing")!=point_state:raise ValueError("checkpoint scaler lineage")
            model=PointNeXtLocalResidualHead(width=256);model.load_state_dict(state["model"],strict=True)
            p=predict(model,t,arm);known_p=p[:64]
            expected=prior[f"{arm}_seed{seed}_raw"][:64]
            if not np.array_equal(known_p,expected):raise AssertionError(f"known64 exact replay {seed}/{arm}; maxabs={np.abs(known_p-expected).max()}")
            ext_p=p[64:];raw[f"{arm}_seed{seed}_raw"]=ext_p;b=apply_block_calibration_v2(ext_p,ext_p[:,:10],recipe_map[(seed,arm)]);frozen[f"{arm}_seed{seed}_binary"]=b
            records.append({"seed":seed,"arm":arm,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"known64_replay_exact":True,"known64_replay_max_abs":0.0,"recipe":recipe_map[(seed,arm)]})
    np.savez_compressed(out/"raw_all_six_before_labels.npz",**raw);np.savez_compressed(out/"binaries_all_six_before_labels.npz",**frozen);write(out/"frozen_records_before_labels.json",records)
    prediction_manifest=freeze_manifest(out,extended,records,cfg,args.config)
    # Only now extract target labels for historical/development metrics.
    y=labels(cfg["labels"],extended);result={};comparisons=[]
    for seed in SEEDS:
        for arm in ARMS:result[f"{arm}_seed{seed}"]=metrics(y,raw[f"{arm}_seed{seed}_raw"],frozen[f"{arm}_seed{seed}_binary"],recipe_map[(seed,arm)])
        for left,right in (("mean","zero"),("local","zero"),("local","mean")):
            a,b=result[f"{left}_seed{seed}"],result[f"{right}_seed{seed}"]
            comparisons.append({"seed":seed,"comparison":left+"-"+right,"score_delta":a["score"]["score"]-b["score"]["score"],"quality_f1_delta":a["score"]["quality_f1"]-b["score"]["quality_f1"],"artefacts_f1_delta":a["score"]["artefacts_f1"]-b["score"]["artefacts_f1"]})
    for name,h in prediction_manifest["files_sha256"].items():
        if sha(out/name)!=h:raise ValueError("Changed predictions after target extraction: "+name)
    write(out/"results.json",{"status":"completed","rows":5890,"records":records,"metrics":result,"comparisons":comparisons,"raw_sha256":sha(out/"raw_all_six_before_labels.npz"),"binaries_sha256":sha(out/"binaries_all_six_before_labels.npz"),"prediction_manifest_sha256":sha(out/"prediction_complete_before_labels.json"),"config_sha256":sha(args.config),"input_sha256":cfg["input_sha256"],"seconds":time.monotonic()-start,"protocol":"Six frozen checkpoints and calibration500 recipes; exact first64 calibration raw replay in B64 before all 5890 raw. All raw/binaries and hash manifest persist before target extraction.","limitations":["Remaining5890 labels have prior development history and are not pristine validation.","Mean retains real XYZ and native global; local-minus-mean tests node descriptor variation conditional on those shared inputs.","No training, recalibration, threshold/seed selection, splice, blend, refit, test inference or submission."]})
if __name__=="__main__":main()
