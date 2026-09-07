"""Bounded disjoint two-stage quality screen over cached fold-0 OOF probabilities."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend

def sha(path: Path) -> str:
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def load(path: Path, ids: pd.Index) -> np.ndarray:
    cols=[f"p_{x}" for x in TARGET_COLUMNS]
    d=pd.read_csv(path,dtype={"item_id":str}).set_index("item_id")
    if not d.index.is_unique or not set(ids).issubset(d.index) or not set(cols).issubset(d):
        raise ValueError(f"invalid cache alignment: {path}")
    a=d.loc[ids,cols].to_numpy(float)
    if not np.isfinite(a).all() or ((a<0)|(a>1)).any(): raise ValueError(f"invalid probability: {path}")
    return a

def features(sig: np.ndarray, dino: np.ndarray, stat: np.ndarray) -> tuple[np.ndarray,np.ndarray,list[str],list[str]]:
    defects=.45*sig[:,:10]+.45*dino[:,:10]+.10*stat[:,:10]
    top3=np.sort(defects,axis=1)[:,-3:].mean(1)
    common=np.column_stack([defects,defects.mean(1),defects.max(1),defects.sum(1),top3,np.prod(1-defects,axis=1)])
    named=[f"defect_{x.removeprefix('OUTPUT:')}" for x in TARGET_COLUMNS[:10]]
    common_names=named+["defect_mean","defect_max","defect_sum","defect_top3_mean","defect_none_product"]
    q=np.column_stack([sig[:,10],dino[:,10]])
    aug=np.column_stack([common,q,q.mean(1),q.min(1),q.max(1),np.abs(q[:,0]-q[:,1]),np.abs(sig[:,:10]-dino[:,:10])])
    aug_names=common_names+["siglip_quality","dino_quality","quality_mean","quality_min","quality_max","quality_absdiff"]+[f"disagree_{x.removeprefix('OUTPUT:')}" for x in TARGET_COLUMNS[:10]]
    return common,aug,common_names,aug_names

def fit(kind: str, x: np.ndarray, y: np.ndarray, seed: int):
    if kind=="logistic":
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=seed)).fit(x,y)
    return CatBoostClassifier(depth=3,iterations=300,learning_rate=.03,l2_leaf_reg=10,random_seed=seed,thread_count=2,verbose=False,allow_writing_files=False).fit(x,y)

def qstats(y: np.ndarray, pred: np.ndarray) -> dict:
    p,r,f,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return {"quality_f1":float(f),"precision":float(p),"recall":float(r),"tp":int(((y==1)&(pred==1)).sum()),"fp":int(((y==0)&(pred==1)).sum()),"fn":int(((y==1)&(pred==0)).sum())}

def choose_quality(ycal, defects_cal, direct_cal, meta_cal, choices):
    best=None
    for weight in choices:
        p=np.column_stack([defects_cal,weight*meta_cal+(1-weight)*direct_cal])
        alpha,rule,thresholds,_=optimize_quality_blend(ycal,p)
        q=(enforce_quality_consistency(p,alpha,rule)[:,-1]>=thresholds[-1]).astype(np.int8)
        candidate=(qstats(ycal[:,-1],q)["quality_f1"],float(weight),float(alpha),rule,thresholds.tolist())
        if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]<best[1]): best=candidate
    return best

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text()); out=args.output
    if (out/"results.json").exists(): raise FileExistsError("fresh output required")
    out.mkdir(parents=True,exist_ok=True); modeldir=Path(cfg["model_output"]); modeldir.mkdir(parents=True,exist_ok=False)
    labels=pd.read_csv(cfg["sources"]["labels"],dtype={"item_id":str}).set_index("item_id")
    folds=pd.read_csv(cfg["sources"]["folds"],dtype={"item_id":str}).set_index("item_id")
    if not labels.index.is_unique or not folds.index.is_unique or set(labels.index) != set(folds.index): raise ValueError("labels/folds ID contract")
    ids=labels.index[folds.loc[labels.index,"fold"].to_numpy()==cfg["fold"]]
    if len(ids)!=cfg["expected_rows"]:raise ValueError("unexpected fold rows")
    y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
    sig=load(Path(cfg["sources"]["siglip_oof"]),ids); dino=load(Path(cfg["sources"]["dino_oof"]),ids); stat=load(Path(cfg["sources"]["stat_oof"]),ids)
    npz=np.load(cfg["sources"]["fixed_stat10_crossfit"],allow_pickle=False)
    if "item_id" not in npz or not np.array_equal(npz["item_id"].astype(str),ids.to_numpy(str)): raise ValueError("stat10 crossfit ID order contract")
    fixed=npz["stat10"]
    if fixed.shape!=(len(ids),len(TARGET_COLUMNS)):raise ValueError("stat10 crossfit shape")
    if not set(np.unique(fixed)).issubset({0,1}): raise ValueError("stat10 crossfit binary contract")
    fixed=fixed.astype(np.int8)
    defects_only,augmented,defect_names,augmented_names=features(sig,dino,stat)
    direct=.5*sig[:,10]+.5*dino[:,10]
    variants=[("defects_only_logistic_c01","logistic",defects_only,defect_names),("defects_only_catboost_d3","catboost",defects_only,defect_names),("augmented_logistic_c01","logistic",augmented,augmented_names),("augmented_catboost_d3","catboost",augmented,augmented_names)]
    splits=calibration_splits(y)
    if len(splits)!=3 or np.unique(np.concatenate([held for _,held in splits])).size != len(ids): raise ValueError("outer held partition contract")
    saved={"item_id":ids.to_numpy(str),"y":y,"fixed_stat10":fixed,"direct_quality":direct,"defect_mix":defects_only[:,:10]}
    split_index={}; records=[]; pooled={}
    for outer_no,(outer_train,held) in enumerate(splits):
      for seed in cfg["inner_protocol"]["seeds"]:
        meta_fit,cal=train_test_split(outer_train,train_size=.70,random_state=seed,stratify=y[outer_train,-1])
        if set(meta_fit)&set(cal) or set(meta_fit)&set(held) or set(cal)&set(held) or (set(meta_fit) | set(cal)) != set(outer_train): raise AssertionError("split leakage")
        split_index[f"outer{outer_no}_seed{seed}_meta_fit"]=meta_fit;split_index[f"outer{outer_no}_seed{seed}_calibration"]=cal;split_index[f"outer{outer_no}_seed{seed}_held"]=held
        # Fair direct reference: alpha/rule/threshold are fit only on the same calibration rows.
        refp=np.column_stack([defects_only[:,:10],direct])
        a,r,t,_=optimize_quality_blend(y[cal],refp[cal])
        rq=(enforce_quality_consistency(refp[held],a,r)[:,-1]>=t[-1]).astype(np.int8)
        key=f"reference_direct_seed{seed}"; pooled.setdefault(key,np.full(len(ids),-1,np.int8))[held]=rq
        saved[f"{key}_outer{outer_no}_raw"]=direct[held];saved[f"{key}_outer{outer_no}_prediction"]=rq
        records.append({"variant":"reference_direct","outer":outer_no,"seed":seed,"meta_fit_rows":len(meta_fit),"calibration_rows":len(cal),"held_rows":len(held),"quality":qstats(y[held,-1],rq),"alpha":float(a),"rule":r,"threshold":float(t[-1]),"quality_ap":float(average_precision_score(y[held,-1],direct[held])),"quality_roc_auc":float(roc_auc_score(y[held,-1],direct[held]))})
        for name,kind,x,names in variants:
          model=fit(kind,x[meta_fit],y[meta_fit,-1],seed); meta_cal=model.predict_proba(x[cal])[:,1];meta_held=model.predict_proba(x[held])[:,1]
          stem=f"outer{outer_no}_seed{seed}_{name}"
          if kind=="logistic":joblib.dump(model,modeldir/(stem+".joblib"))
          else:model.save_model(modeldir/(stem+".cbm"))
          for strategy,weights in [("pure",[1.0]),("hybrid",cfg["shrinkage"]["meta_vs_direct_weights"])]:
            best=choose_quality(y[cal],defects_only[cal,:10],direct[cal],meta_cal,weights)
            _,weight,a,r,t=best;pheld=np.column_stack([defects_only[held,:10],weight*meta_held+(1-weight)*direct[held]])
            q=(enforce_quality_consistency(pheld,a,r)[:,-1]>=t[-1]).astype(np.int8)
            key=f"{name}_{strategy}_seed{seed}";pooled.setdefault(key,np.full(len(ids),-1,np.int8))[held]=q
            saved[f"{key}_outer{outer_no}_meta_raw"]=meta_held;saved[f"{key}_outer{outer_no}_combined_raw"]=pheld[:,-1];saved[f"{key}_outer{outer_no}_prediction"]=q
            records.append({"variant":name,"strategy":strategy,"outer":outer_no,"seed":seed,"meta_fit_rows":len(meta_fit),"calibration_rows":len(cal),"held_rows":len(held),"features":names,"quality":qstats(y[held,-1],q),"meta_ap":float(average_precision_score(y[held,-1],meta_held)),"meta_roc_auc":float(roc_auc_score(y[held,-1],meta_held)),"shrink_weight":weight,"alpha":a,"rule":r,"threshold":t[-1],"calibration_quality_f1":best[0],"model_file":str(modeldir/(stem+(".joblib" if kind=="logistic" else ".cbm")))})
        print(f"outer={outer_no} seed={seed} completed",flush=True)
    np.savez_compressed(out/"split_indices.npz",**split_index)
    np.savez_compressed(out/"raw_held_probabilities.npz",**saved)
    results=[]; rng=np.random.default_rng(cfg["bootstrap"]["seed"])
    for key,q in pooled.items():
      if (q<0).any():raise AssertionError("incomplete held predictions")
      pred=fixed.copy();pred[:,-1]=q; metric=competition_score(y,pred); qs=qstats(y[:,-1],q)
      ref=pooled[f"reference_direct_seed{key.rsplit('seed',1)[1]}"];deltas=[]
      for _ in range(cfg["bootstrap"]["replicates"]):
        ix=rng.integers(0,len(y),len(y));deltas.append(10*(qstats(y[ix,-1],q[ix])["quality_f1"]-qstats(y[ix,-1],ref[ix])["quality_f1"]))
      results.append({"name":key,"metrics":metric,"quality":qs,"delta_from_same_seed_reference":metric["score"]-competition_score(y,np.column_stack([fixed[:,:10],ref]))["score"],"conditional_bootstrap_95":np.quantile(deltas,[.025,.975]).tolist()})
    sources={p:sha(Path(p)) for p in cfg["sources"].values() if isinstance(p,str)}
    historical=json.loads(Path(cfg["sources"]["historical_compositional"]).read_text())
    output={"run_id":cfg["run_id"],"rows":len(ids),"ids_sha256":hashlib.sha256("\n".join(ids).encode()).hexdigest(),"source_sha256":sources,"feature_schemas":{"defects_only":defect_names,"augmented":augmented_names},"per_outer_seed":records,"pooled":results,"historical_baseline_separate":historical["metrics"],"fixed_defect_invariant":True,"note":"All base OOF components/checkpoint selection reused fold 0; this is a bounded development screen, not independent validation or an LB estimate."}
    (out/"results.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({"pooled":results},indent=2),flush=True)
if __name__=="__main__":main()
