"""Read-only screen decomposition for the frozen PointNeXt local-head run."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from src.config import TARGET_COLUMNS

RUN = Path("experiments/dino/reports/20260910_pointnext_local_head_r01")
PRED = RUN / "output/predictions.npz"
RESULTS = RUN / "output/results.json"
MANIFEST = Path("experiments/siglip/reports/siglip_quality_rank_control/manifest.json")
LABELS = Path("data/AIC_data/train.csv")
ARMS = ("zero", "mean", "local")
SEEDS = (42, 43)

def sha(p: Path) -> str:
    with p.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
def labels_for(ids: list[str]) -> np.ndarray:
    tab = pd.read_csv(LABELS, dtype={"item_id": str}, usecols=["item_id", *TARGET_COLUMNS]).set_index("item_id")
    if tab.index.duplicated().any() or any(x not in tab.index for x in ids): raise ValueError("label ID coverage")
    y = tab.loc[ids, TARGET_COLUMNS].to_numpy()
    if y.shape != (len(ids),11) or not np.isin(y,[0,1]).all(): raise ValueError("binary labels")
    return y.astype(np.int8)
def metrics(y: np.ndarray, p: np.ndarray, b: np.ndarray) -> dict:
    support = y[:,:10].sum(0).astype(np.int64)
    f1 = f1_score(y,b,average=None,zero_division=0)
    ap = average_precision_score(y,p,average=None)
    weights = support / support.sum()
    components = np.concatenate([10 * weights * f1[:10], [10 * f1[10]]])
    return {"raw_ap":ap.tolist(),"f1":f1.tolist(),"tp":((y==1)&(b==1)).sum(0).astype(int).tolist(),"fp":((y==0)&(b==1)).sum(0).astype(int).tolist(),"fn":((y==1)&(b==0)).sum(0).astype(int).tolist(),"support":y.sum(0).astype(int).tolist(),"score_contribution":components.tolist(),"score":float(components.sum()),"artefacts_f1":float((weights*f1[:10]).sum()),"quality_f1":float(f1[10])}
def delta(left: dict, right: dict) -> dict:
    c=np.asarray(left["score_contribution"])-np.asarray(right["score_contribution"])
    return {"score_delta":float(left["score"]-right["score"]),"contribution_delta":c.tolist(),"contribution_delta_sum":float(c.sum()),"raw_ap_delta":(np.asarray(left["raw_ap"])-np.asarray(right["raw_ap"])).tolist(),"f1_delta":(np.asarray(left["f1"])-np.asarray(right["f1"])).tolist(),"tp_delta":(np.asarray(left["tp"])-np.asarray(right["tp"])).astype(int).tolist(),"fp_delta":(np.asarray(left["fp"])-np.asarray(right["fp"])).astype(int).tolist(),"fn_delta":(np.asarray(left["fn"])-np.asarray(right["fn"])).astype(int).tolist()}
def quality_transitions(yq:np.ndarray, before:np.ndarray, after:np.ndarray) -> dict:
    return {"truegood_recovered":int(((yq==1)&(before==0)&(after==1)).sum()),"truegood_lost":int(((yq==1)&(before==1)&(after==0)).sum()),"falsegood_added":int(((yq==0)&(before==0)&(after==1)).sum()),"falsegood_corrected":int(((yq==0)&(before==1)&(after==0)).sum())}
def singleton_breakdown(y:np.ndarray, before:np.ndarray, after:np.ndarray) -> dict:
    defect_count=y[:,:10].sum(1); singleton=(y[:,10]==0)&(defect_count==1)
    out={"total_single_defect_negative":int(singleton.sum()),"by_sole_defect":{}}
    for j,name in enumerate(TARGET_COLUMNS[:10]):
        ix=singleton&(y[:,j]==1)
        if ix.any(): out["by_sole_defect"][name]={"rows":int(ix.sum()),**quality_transitions(y[:,10][ix],before[ix],after[ix])}
    return out
def main():
    parts=json.loads(MANIFEST.read_text())["parts"]; screen=list(map(str,parts["screen"]["ids"]))
    if len(screen)!=1021 or len(set(screen))!=1021: raise ValueError("screen manifest")
    y=labels_for(screen)
    with np.load(PRED,allow_pickle=False) as z:
        ids=z["item_id"].astype(str).tolist()
        if ids[500:] != screen or len(ids)!=1521: raise ValueError("prediction screen ID alignment")
        per={}
        for seed in SEEDS:
            for arm in ARMS:
                p=z[f"{arm}_seed{seed}_raw"][500:].astype(np.float64); b=z[f"{arm}_seed{seed}_binary"][500:].astype(np.int8)
                per[f"{arm}_seed{seed}"]=metrics(y,p,b)
    comparisons={}
    for seed in SEEDS:
        for left,right in (("mean","zero"),("local","zero"),("local","mean")):
            comparisons[f"{left}_minus_{right}_seed{seed}"]=delta(per[f"{left}_seed{seed}"],per[f"{right}_seed{seed}"])
    qtrans={}; singleton={}
    with np.load(PRED,allow_pickle=False) as z:
        for seed in SEEDS:
            for left,right in (("mean","zero"),("local","zero"),("local","mean")):
                after=z[f"{left}_seed{seed}_binary"][500:,10].astype(np.int8); before=z[f"{right}_seed{seed}_binary"][500:,10].astype(np.int8)
                key=f"{left}_minus_{right}_seed{seed}";qtrans[key]=quality_transitions(y[:,10],before,after); singleton[key]=singleton_breakdown(y,before,after)
    stable={}
    for comparison in ("mean_minus_zero","local_minus_zero","local_minus_mean"):
        rows=[]
        for j,name in enumerate(TARGET_COLUMNS):
            a=comparisons[f"{comparison}_seed42"]; b=comparisons[f"{comparison}_seed43"]
            rows.append({"label":name,"raw_ap_delta_seed42":a["raw_ap_delta"][j],"raw_ap_delta_seed43":b["raw_ap_delta"][j],"f1_delta_seed42":a["f1_delta"][j],"f1_delta_seed43":b["f1_delta"][j],"contribution_delta_seed42":a["contribution_delta"][j],"contribution_delta_seed43":b["contribution_delta"][j],"same_sign_raw_ap":bool(np.sign(a["raw_ap_delta"][j])==np.sign(b["raw_ap_delta"][j]) and a["raw_ap_delta"][j]!=0),"same_sign_f1":bool(np.sign(a["f1_delta"][j])==np.sign(b["f1_delta"][j]) and a["f1_delta"][j]!=0)})
        stable[comparison]=rows
    payload={"status":"completed_read_only","scope":"fixed screen1021 only; no model, calibration, threshold, or prediction changes","inputs":{"predictions":str(PRED),"predictions_sha256":sha(PRED),"results":str(RESULTS),"results_sha256":sha(RESULTS),"manifest":str(MANIFEST),"manifest_sha256":sha(MANIFEST),"labels":str(LABELS),"labels_sha256":sha(LABELS)},"target_columns":TARGET_COLUMNS,"score_formula":"10*quality_F1 + 10*support-weighted_F1_over_10_defects","metrics":per,"comparisons":comparisons,"quality_transitions":qtrans,"single_defect_negative_quality_transitions":singleton,"stable_per_label":stable,"limitations":["Screen1021 was reused development evaluation; this is descriptive, not a new frozen recipe or promotion.","Quality transition counts use each arm's already-frozen calibration500 threshold; they are not threshold-normalized causal effects.","Single-defect negative groups are defined from gold labels and describe error composition only; they do not establish PointNeXt or neighbour-coverage causality."]}
    for key,value in comparisons.items():
        if not np.isclose(value["score_delta"],value["contribution_delta_sum"],atol=1e-12): raise AssertionError("component sum "+key)
    out=RUN/"data_analysis";out.mkdir(exist_ok=True);(out/"results.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
if __name__=='__main__': main()
