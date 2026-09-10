"""Staged-label, fixed six-fit PointNeXt local residual ablation. No implicit launch."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from src.block_calibration_v2 import apply_block_calibration_v2, fit_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency
from src.nested_seven_contract import ids_sha256
from src.pointnext_local_residual_head import PointNeXtLocalResidualHead
from src.tabular_pipeline import assemble, cleaned_geometry
from scripts.evaluate_dino_dense_depth_extended import transform_geometry

ARMS = ("zero", "mean", "local")
def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
def read_ids(path):
    ids = pd.read_csv(path, dtype={"item_id": str}, usecols=["item_id"])["item_id"].astype(str).tolist()
    if not ids or len(ids) != len(set(ids)): raise ValueError("duplicate/empty IDs: " + str(path))
    return ids
def labels(path, ids):
    table = pd.read_csv(path, dtype={"item_id": str}, usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    if table.index.duplicated().any() or any(x not in table.index for x in ids): raise ValueError("labels ID coverage")
    value = table.loc[ids, TARGET_COLUMNS].to_numpy()
    if value.shape != (len(ids), 11) or not np.isin(value, [0, 1]).all(): raise ValueError("labels binary before casting")
    return value.astype(np.int8)
def cache_rows(cache, ids_path, ids, width):
    loc = pd.Index(read_ids(ids_path)).get_indexer(ids)
    if (loc < 0).any(): raise ValueError("visual ID coverage")
    x = np.asarray(np.load(cache, mmap_mode="r")[loc], dtype=np.float32)
    if x.shape != (len(ids), 6, width) or not np.isfinite(x).all(): raise ValueError("visual cache shape/finite")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm <= 0).any(): raise ValueError("visual norm")
    return x / norm
def fixed_orders(seed, n):
    g = torch.Generator().manual_seed(seed)
    return [torch.randperm(n, generator=g).numpy().astype(np.int32) for _ in range(40)]
def normalize_points(local, xyz, global_, mask, train_rows):
    """One train-only channel normalizer, before local/mean arm formation."""
    def stat(x, tokenwise):
        fit = x[:train_rows]
        if tokenwise:
            valid = mask[:train_rows].reshape(-1)
            fit = fit.reshape(-1, fit.shape[-1])[valid]
        median = np.nanmedian(fit, axis=0); median = np.where(np.isfinite(median), median, 0.).astype(np.float32)
        filled = np.where(np.isfinite(x), x, median)
        base = filled[:train_rows]
        if tokenwise: base = base.reshape(-1, base.shape[-1])[mask[:train_rows].reshape(-1)]
        mean = base.mean(0).astype(np.float32); std = np.maximum(base.std(0).astype(np.float32), 1e-6)
        # Point features are finite at input.  Preserve a shared affine transform;
        # clipping here would change the local-versus-mean matched control.
        return ((filled - mean) / std).astype(np.float32), {"median": median.tolist(), "mean": mean.tolist(), "std": std.tolist()}
    l, ls = stat(local, True); p, ps = stat(xyz, True); g, gs = stat(global_, False)
    if not (np.isfinite(l).all() and np.isfinite(p).all() and np.isfinite(g).all()): raise ValueError("point normalization finite")
    # Same-stage arithmetic mean is taken after the common train-only transform.
    count = mask.sum(1, keepdims=True).clip(min=1).astype(np.float32)
    mean = (l * mask[..., None]).sum(1, keepdims=True) / count[..., None]
    return l, np.broadcast_to(mean, l.shape).copy(), p, g, {"local": ls, "xyz": ps, "native_global": gs, "fit_rows": int(train_rows), "fit_ids_sha256": None, "mean_arm": "repeat arithmetic mean of train-only-normalized same-stage local64"}
def point_required_paths(root: Path) -> list[str]:
    return [str(root / f"{k}.npy") for k in ("local", "positions", "global", "mask")] + [str(root / "ids.csv"), str(root / "complete.json")]
def load_points(cfg, ids):
    root = Path(cfg["point_root"]); complete = root / "complete.json"
    if not complete.exists() or cfg.get("point_complete_sha256") is None: raise RuntimeError("PointNeXt cache completion/pin required before fit")
    if sha(complete) != cfg["point_complete_sha256"]: raise ValueError("PointNeXt complete pin")
    expected_hashes = cfg.get("point_artifacts_sha256")
    required_paths = point_required_paths(root)
    if not isinstance(expected_hashes, dict) or set(expected_hashes) != set(required_paths):
        raise RuntimeError("PointNeXt per-artifact SHA pins required before fit")
    for path in required_paths:
        if sha(path) != expected_hashes[path]: raise ValueError("PointNeXt artifact pin: " + path)
    meta = json.loads(complete.read_text())
    if not meta.get("complete") or meta.get("labels_read") is not False or meta.get("rows") != 3074: raise ValueError("PointNeXt completion contract")
    point_ids = read_ids(root / "ids.csv")
    if point_ids != ids: raise ValueError("PointNeXt fixed manifest order")
    arrays = {k: np.asarray(np.load(root / f"{k}.npy", mmap_mode="r"), dtype=(bool if k == "mask" else np.float32)) for k in ("local", "positions", "global", "mask")}
    if arrays["local"].shape != (3074, 64, 1024) or arrays["positions"].shape != (3074,64,3) or arrays["global"].shape != (3074,1024) or arrays["mask"].shape != (3074,64): raise ValueError("PointNeXt array shapes")
    if not (np.isfinite(arrays["local"]).all() and np.isfinite(arrays["positions"]).all() and np.isfinite(arrays["global"]).all() and arrays["mask"].any(1).all()): raise ValueError("PointNeXt arrays finite/mask")
    return arrays, {path: expected_hashes[path] for path in required_paths}
def args_for(t, arm, ix):
    return (t["visual"][ix], t["geometry"][ix], t["local_mean"][ix] if arm == "mean" else t["local"][ix], t["xyz"][ix], t["native_global"][ix], t["mask"][ix], arm != "zero")
def predict(model, tensors, arm, idx):
    model.eval(); result=[]
    with torch.inference_mode():
        for b in idx.split(64): result.append(torch.sigmoid(model(*args_for(tensors, arm, b))).cpu().numpy())
    p = np.concatenate(result)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any(): raise ValueError("probability finite/range")
    return p
def evaluate(y, p, b, recipe):
    recon = enforce_quality_consistency(p, recipe["quality"]["alpha"], recipe["quality"]["rule"])
    return {"score": competition_score(y,b), "raw_ap": average_precision_score(y,p,average=None).tolist(), "reconciled_ap": average_precision_score(y,recon,average=None).tolist(), "label_f1":f1_score(y,b,average=None,zero_division=0).tolist(), "tp":((y==1)&(b==1)).sum(0).astype(int).tolist(), "fp":((y==0)&(b==1)).sum(0).astype(int).tolist(), "fn":((y==1)&(b==0)).sum(0).astype(int).tolist()}
def check(cfg, path):
    expected = {"epochs":40,"batch_size":64,"learning_rate":.0005,"weight_decay":.01,"threads":4,"width":256,"seeds":[42,43],"arms":["zero","mean","local"]}
    if cfg["recipe"] != expected or cfg["config_path"] != str(path): raise ValueError("fixed recipe/config")
    required = {"scripts/train_pointnext_local_head_r01.py","src/pointnext_local_residual_head.py","src/frozen_view_head.py","src/tabular_pipeline.py","src/block_calibration_v2.py","src/calibration_thresholds.py","src/metrics.py","src/config.py","src/nested_seven_contract.py","scripts/evaluate_dino_dense_depth_extended.py",cfg["manifest"],cfg["labels"],cfg["preprocessing"],cfg["dino_cache"],cfg["dino_ids"],cfg["siglip_cache"],cfg["siglip_ids"],*(str(Path(cfg["data_root"])/f"train_{x}.csv") for x in ("features","topology","stat_v1"))}
    if not required.issubset(cfg["input_sha256"]): raise ValueError("missing input pin")
    for p,h in cfg["input_sha256"].items():
        if sha(p) != h: raise ValueError("input pin mismatch: "+p)
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,required=True); args=parser.parse_args(); cfg=json.loads(args.config.read_text()); check(cfg,args.config)
    out,models=Path(cfg["output"]),Path(cfg["models"])
    if out.exists() or models.exists(): raise FileExistsError("fresh outputs required")
    parts=json.loads(Path(cfg["manifest"]).read_text())["parts"]; train,cal,screen=[list(map(str,parts[x]["ids"])) for x in ("train","calibration","screen")]; ids=train+cal+screen
    if [len(train),len(cal),len(screen)] != [1553,500,1021] or len(set(ids)) != 3074: raise ValueError("fixed manifest")
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    dino=cache_rows(cfg["dino_cache"],cfg["dino_ids"],ids,1536); sig=cache_rows(cfg["siglip_cache"],cfg["siglip_ids"],ids,2304); visual=np.concatenate([dino,sig],-1)/np.sqrt(2.)
    scaler=json.loads(Path(cfg["preprocessing"]).read_text())
    if scaler["fit_ids_sha256"] != ids_sha256(train): raise ValueError("fixed geometry train identity")
    frame=cleaned_geometry(assemble(Path(cfg["data_root"]),"train")[0]); geometry=transform_geometry(frame,ids,scaler)
    points, point_hashes=load_points(cfg,ids); local,local_mean,xyz,global_,point_scaler=normalize_points(points["local"],points["positions"],points["global"],points["mask"],len(train)); point_scaler["fit_ids_sha256"] = ids_sha256(train)
    t={"visual":torch.from_numpy(visual.astype(np.float32)),"geometry":torch.from_numpy(geometry),"local":torch.from_numpy(local),"local_mean":torch.from_numpy(local_mean),"xyz":torch.from_numpy(xyz),"native_global":torch.from_numpy(global_),"mask":torch.from_numpy(points["mask"])}
    if not all(torch.isfinite(v).all() for k,v in t.items() if k != "mask"): raise ValueError("tensor finite")
    ytrain=labels(cfg["labels"],train); pos=torch.from_numpy(((len(train)-ytrain.sum(0))/np.maximum(ytrain.sum(0),1))**.5).float().clamp(.75,6); loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=pos)
    out.mkdir(parents=True);models.mkdir(parents=True); write(out/"preprocessing.json",{"geometry":scaler,"point":point_scaler,"point_artifact_sha256":point_hashes}); write(out/"input_artifacts.json",{"point_artifact_sha256":point_hashes,"visual_contract":"DINO1536+SigLIP2304 per-view L2 then concat/sqrt2","arms":"zero exact residual0; mean repeated same-stage arithmetic local mean; local actual64 tokens"})
    records=[]; raw={"item_id":np.asarray(cal+screen,dtype="U36")}; start=time.monotonic(); train_ix=torch.arange(len(train)); eval_ix=torch.arange(len(train),len(ids))
    for seed in cfg["recipe"]["seeds"]:
        torch.manual_seed(seed);np.random.seed(seed); proto=PointNeXtLocalResidualHead(width=256); initial=copy.deepcopy(proto.state_dict()); ip=models/f"initial_seed{seed}.pt";torch.save(initial,ip); orders=fixed_orders(seed,len(train)); op=out/f"seed{seed}_orders.npz";np.savez_compressed(op,**{f"epoch{i+1}":o for i,o in enumerate(orders)})
        for arm in ARMS:
            torch.manual_seed(seed);np.random.seed(seed); model=PointNeXtLocalResidualHead(width=256);model.load_state_dict(initial,strict=True); opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40); hist=[]
            updates = 0
            for epoch_number, order in enumerate(orders, start=1):
                model.train(); losses=[]
                for off in range(0,len(order),64):
                    take=torch.from_numpy(order[off:off+64]);opt.zero_grad(set_to_none=True);loss=loss_fn(model(*args_for(t,arm,take)),torch.from_numpy(ytrain[order[off:off+64]]).float())
                    if not torch.isfinite(loss):raise FloatingPointError("loss")
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates += 1;losses.append(float(loss.detach()))
                sched.step();hist.append(float(np.mean(losses)))
                if epoch_number % 5 == 0:
                    progress = {"pid": os.getpid(), "seed": seed, "arm": arm, "epoch": epoch_number,
                                "loss": hist[-1], "successful_updates": updates,
                                "expected_updates_at_epoch": epoch_number * ((len(train) + 63) // 64),
                                "elapsed_seconds": time.monotonic() - start,
                                "label_stage": "train_only"}
                    write(out / "progress.json", progress)
                    print(json.dumps(progress, allow_nan=False), flush=True)
            expected_updates = 40 * ((len(train) + 63) // 64)
            if updates != expected_updates or updates != 1000: raise AssertionError("fixed update count")
            ck=models/f"{arm}_seed{seed}.pt";torch.save({"model":model.state_dict(),"seed":seed,"arm":arm,"epochs":40,"training_ids":train,"calibration_ids":cal,"screen_ids":screen,"geometry_preprocessing":scaler,"point_preprocessing":point_scaler,"initial_sha256":sha(ip),"orders_sha256":sha(op),"config_sha256":sha(args.config)},ck)
            p=predict(model,t,arm,eval_ix); restored=PointNeXtLocalResidualHead(width=256);restored.load_state_dict(torch.load(ck,map_location="cpu",weights_only=False)["model"],strict=True); replay=predict(restored,t,arm,eval_ix);err=float(np.abs(p-replay).max())
            if err != 0.:raise AssertionError("CPU replay")
            raw[f"{arm}_seed{seed}_raw"]=p;records.append({"seed":seed,"arm":arm,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"initial_sha256":sha(ip),"orders_sha256":sha(op),"training_ids_sha256":ids_sha256(train),"calibration_ids_sha256":ids_sha256(cal),"screen_ids_sha256":ids_sha256(screen),"updates":updates,"expected_updates":expected_updates,"cpu_replay_max_abs":err,"loss_history":hist})
    raw_path=out/"raw_all_six_before_calibration_labels.npz";np.savez_compressed(raw_path,**raw);write(out/"training_runs_before_calibration.json",records)
    ycal=labels(cfg["labels"],cal); frozen={"item_id":np.asarray(cal+screen,dtype="U36")}; recipes=[]
    for r in records:
        p=raw[f"{r['arm']}_seed{r['seed']}_raw"];recipe=fit_block_calibration_v2(ycal,p[:len(cal)],p[:len(cal),:10]);frozen[f"{r['arm']}_seed{r['seed']}_binary"]=apply_block_calibration_v2(p,p[:,:10],recipe);recipes.append({"seed":r["seed"],"arm":r["arm"],"recipe":recipe})
    frozen_path=out/"recipes_binaries_before_screen_labels.npz";np.savez_compressed(frozen_path,**frozen);write(out/"calibration_recipes.json",recipes)
    yscreen=labels(cfg["labels"],screen); result={}; comparisons=[]
    for r in records:
        key=f"{r['arm']}_seed{r['seed']}";p=raw[key+"_raw"];b=frozen[key+"_binary"];recipe=next(x["recipe"] for x in recipes if x["seed"]==r["seed"] and x["arm"]==r["arm"]);result[key]=evaluate(yscreen,p[len(cal):],b[len(cal):],recipe)
    for seed in cfg["recipe"]["seeds"]:
        for left,right in (("local","mean"),("local","zero"),("mean","zero")):
            a,b=result[f"{left}_seed{seed}"],result[f"{right}_seed{seed}"];comparisons.append({"seed":seed,"comparison":left+"-"+right,"score_delta":a["score"]["score"]-b["score"]["score"],"quality_f1_delta":a["score"]["quality_f1"]-b["score"]["quality_f1"],"artefacts_f1_delta":a["score"]["artefacts_f1"]-b["score"]["artefacts_f1"]})
    payload={**raw,**frozen}
    if not np.array_equal(raw["item_id"],frozen["item_id"]):raise ValueError("payload IDs")
    np.savez_compressed(out/"predictions.npz",**payload);write(out/"results.json",{"status":"completed","fits":6,"records":records,"metrics":result,"comparisons":comparisons,"raw_sha256":sha(raw_path),"frozen_sha256":sha(frozen_path),"config_sha256":sha(args.config),"input_sha256":cfg["input_sha256"],"seconds":time.monotonic()-start,"protocol":"Raw all six/reload replay before calibration labels; all six calibration recipes/binaries before screen labels. Primary comparisons local−mean and local−zero; no arm/seed selection."})
if __name__ == "__main__": main()
