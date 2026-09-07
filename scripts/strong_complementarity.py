"""Heldout complementarity: current strong OOF plus legacy ConvNeXt family."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_thresholds

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def logit(p):
    p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
def calibrate(y, pc, ph):
    best=None
    for rule in ("product","max"):
        for alpha in np.linspace(0,1,21):
            z=enforce_quality_consistency(pc,float(alpha),rule); th=optimize_thresholds(y,z); row=(competition_score(y,z>=th)["score"],float(alpha),rule,th)
            if best is None or row[0]>best[0]: best=row
    _,alpha,rule,th=best
    return (enforce_quality_consistency(ph,alpha,rule)>=th).astype(np.int8),{"alpha":alpha,"rule":rule,"thresholds":th.tolist()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); args=ap.parse_args()
    cp=Path(args.config); cfg=json.loads(cp.read_text()); out=Path(cfg["output"])
    if (out/"results.json").exists(): raise FileExistsError(out/"results.json")
    labels=pd.read_csv(cfg["labels"],dtype={"item_id":str}).set_index("item_id"); folds=pd.read_csv(cfg["folds"],dtype={"item_id":str}).set_index("item_id"); ids=labels.index
    if not ids.is_unique or set(ids)!=set(folds.index): raise ValueError("labels/folds must be same unique IDs")
    pp=[]; alignment={}
    for source in cfg["sources"]:
        frame=pd.read_csv(source["path"],dtype={"item_id":str}).set_index("item_id")
        if not frame.index.is_unique or set(frame.index)!=set(ids): raise ValueError(f"not common full-ID source: {source['path']}")
        p=frame.loc[ids,["p_"+x for x in TARGET_COLUMNS]].to_numpy(float)
        if not np.isfinite(p).all() or p.min()<0 or p.max()>1: raise ValueError(f"invalid probabilities: {source['path']}")
        pp.append(p); alignment[source["name"]]={"rows":len(frame),"id_order_matches":bool(np.array_equal(frame.loc[ids].index.to_numpy(),ids.to_numpy()))}
    p=np.stack(pp,axis=2); y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
    base=.45*p[:,:,0]+.45*p[:,:,1]+.10*p[:,:,2]
    outp={f"baseline_s{s}":np.zeros_like(y) for s in cfg["seeds"]}
    outp.update({f"same_label_c{c:g}_s{s}":np.zeros_like(y) for c in cfg["regularization"] for s in cfg["seeds"]})
    records=[]; splits={}
    for outer,(otr,held) in enumerate(calibration_splits(y)):
      for seed in cfg["seeds"]:
        fit,cal=train_test_split(otr,train_size=.70,random_state=seed,stratify=y[otr,-1])
        if set(fit)&set(cal) or set(fit)&set(held) or set(cal)&set(held): raise RuntimeError("overlapping split")
        for n,v in (("fit",fit),("cal",cal),("held",held)): splits[f"o{outer}_s{seed}_{n}"]=v
        binary,recipe=calibrate(y[cal],base[cal],base[held]); outp[f"baseline_s{seed}"][held]=binary; records.append({"method":"baseline","outer":outer,"seed":seed,"calibration":recipe,"metrics":competition_score(y[held],binary)})
        for c in cfg["regularization"]:
          pc=np.empty((len(cal),11)); ph=np.empty((len(held),11))
          for j in range(11):
            m=LogisticRegression(C=c,max_iter=2000,random_state=seed); m.fit(logit(p[fit,j,:]),y[fit,j]); pc[:,j]=m.predict_proba(logit(p[cal,j,:]))[:,1]; ph[:,j]=m.predict_proba(logit(p[held,j,:]))[:,1]
          binary,recipe=calibrate(y[cal],pc,ph); name=f"same_label_c{c:g}_s{seed}"; outp[name][held]=binary; records.append({"method":f"same_label_c{c:g}","outer":outer,"seed":seed,"calibration":recipe,"metrics":competition_score(y[held],binary)})
    pooled=[]
    for name,pred in outp.items():
      seed=int(name.rsplit("_s",1)[1]); met=competition_score(y,pred); _,_,f1,support=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
      pooled.append({"name":name,"metrics":met,"delta_from_baseline":met["score"]-competition_score(y,outp[f"baseline_s{seed}"])["score"],"per_label":{x:{"f1":float(f1[j]),"support":int(support[j])} for j,x in enumerate(TARGET_COLUMNS)}})
    rng=np.random.default_rng(20260907); comparisons=[]
    for row in pooled:
      if row["name"].startswith("baseline_"): continue
      seed=int(row["name"].rsplit("_s",1)[1]); delta=[]
      for _ in range(500):
        ix=rng.integers(0,len(y),len(y)); delta.append(competition_score(y[ix],outp[row["name"]][ix])["score"]-competition_score(y[ix],outp[f"baseline_s{seed}"][ix])["score"])
      comparisons.append({"name":row["name"],"delta":row["delta_from_baseline"],"conditional_bootstrap95":np.quantile(delta,[.025,.975]).tolist()})
    np.savez_compressed(out/"predictions.npz",item_id=ids.to_numpy(str),y=y,**outp); np.savez_compressed(out/"splits.npz",**splits)
    result={"rows":len(ids),"alignment":alignment,"pooled":pooled,"comparisons":comparisons,"per_partition":records,"source_sha256":{s["name"]:digest(s["path"]) for s in cfg["sources"]},"config_sha256":digest(cp),"script_sha256":digest(__file__),"note":"Fit/cal/held rows are disjoint. Component OOF provenance is heterogeneous; source checkpoint selection/training may overlap evaluated labels. This is descriptive cross-calibration, not nested independent validation."}
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({x["name"]:x["metrics"] for x in pooled},indent=2))
if __name__=="__main__": main()
