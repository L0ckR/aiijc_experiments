"""Fixed CPU screen of frozen 3D-PAQA scores/features."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from src.block_calibration import fit_block_calibration, apply_block_calibration

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def logit(p): return np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))
def fit_heads(xtr,ytr,x):
    out=np.empty((len(x),11),np.float32)
    for j in range(11):
        model=LogisticRegression(C=.1,class_weight="balanced",solver="liblinear",max_iter=1000,random_state=42)
        model.fit(xtr,ytr[:,j]);out[:,j]=model.predict_proba(x)[:,1]
    return out
def fit_catboost(xtr,ytr,x):
    out=np.empty((len(x),11),np.float32)
    for j in range(11):
        model=CatBoostClassifier(iterations=400,depth=4,learning_rate=.05,l2_leaf_reg=5,loss_function="Logloss",auto_class_weights="Balanced",thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)
        model.fit(xtr,ytr[:,j]);out[:,j]=model.predict_proba(x)[:,1]
    return out
def metric(y,b): return competition_score(y,b.astype(np.int8))
def diagnostics(y,b,p=None):
    total=y[:,:10].sum(); rows=[]
    for j,name in enumerate(TARGET_COLUMNS):
        f=float(f1_score(y[:,j],b[:,j],zero_division=0)); support=int(y[:,j].sum())
        rows.append({"label":name,"f1":f,"support":support,"score_contribution":float(10*f if j==10 else 10*f*support/total),"AP":None if p is None else float(average_precision_score(y[:,j],p[:,j]))})
    q=y[:,-1]; pred=b[:,-1]
    return rows,{"tp":int(((q==1)&(pred==1)).sum()),"fp":int(((q==0)&(pred==1)).sum()),"fn":int(((q==1)&(pred==0)).sum()),"tn":int(((q==0)&(pred==0)).sum())}
def bootstrap(y,a,b,seed):
    rng=np.random.default_rng(seed); d=[]
    for _ in range(1000):
        ix=rng.integers(0,len(y),len(y));d.append(metric(y[ix],a[ix])["score"]-metric(y[ix],b[ix])["score"])
    return np.quantile(d,[.025,.975]).tolist()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);a=ap.parse_args()
    cp=Path(a.config);c=json.loads(cp.read_text());out=Path(c["report"])
    if (out/"results.json").exists():raise FileExistsError("fresh run required")
    m=json.loads(Path(c["manifest"]).read_text()); names=("train","calibration","screen")
    lists=[m["parts"][k]["ids"] for k in names]; assert list(map(len,lists))==[1553,500,1021]
    ids=np.asarray(sum(lists,[]),str);assert len(set(ids))==3074
    y=pd.read_csv(c["labels"],dtype={"item_id":str}).set_index("item_id").loc[ids,TARGET_COLUMNS].to_numpy(np.int8)
    if sha(c["cache"]) != c["cache_sha256"]: raise ValueError("cache hash differs from preregistration")
    z=np.load(c["cache"],allow_pickle=False); zid=z["item_id"].astype(str)
    if len(set(zid))!=len(zid) or set(zid)!=set(ids):raise ValueError("cache ID contract")
    ix=pd.Index(zid).get_indexer(ids);emb=np.asarray(z["embedding"][ix],np.float32);scores=np.asarray(z["scores"][ix],np.float32)
    if emb.shape!=(3074,512) or scores.shape!=(3074,6) or not np.isfinite(emb).all() or not np.isfinite(scores).all():raise ValueError("cache shape/finite")
    tr=slice(0,1553);cal=slice(1553,2053);scr=slice(2053,None)
    predictions={"item_id":ids[2053:],"y":y[scr]};records=[]
    learned={}
    for arm,x in (("paqa6_lr",scores),("paqa518_lr",np.column_stack([emb,scores]))):
        scaler=StandardScaler().fit(x[tr]); xx=scaler.transform(x)
        p=fit_heads(xx[tr],y[tr],xx); recipe=fit_block_calibration(y[cal],p[cal],p[cal,:10]);b=apply_block_calibration(p[scr],p[scr,:10],recipe)
        learned[arm]=p;predictions[arm+"_binary"]=b;predictions[arm+"_probability"]=p[scr]
        per,qdiag=diagnostics(y[scr],b,p[scr]);records.append({"seed":42,"arm":arm,"metrics":metric(y[scr],b),"per_label":per,"quality_confusion":qdiag,"calibration":recipe})
    p=fit_catboost(scores[tr],y[tr],scores)
    recipe=fit_block_calibration(y[cal],p[cal],p[cal,:10]);b=apply_block_calibration(p[scr],p[scr,:10],recipe)
    learned["paqa6_cb"]=p;predictions["paqa6_cb_binary"]=b;predictions["paqa6_cb_probability"]=p[scr]
    per,qdiag=diagnostics(y[scr],b,p[scr]);records.append({"seed":42,"arm":"paqa6_cb","metrics":metric(y[scr],b),"per_label":per,"quality_confusion":qdiag,"calibration":recipe})
    for seed in c["seeds"]:
        bz=np.load(c["baseline"][str(seed)],allow_pickle=False);bp=np.asarray(bz["probabilities"],np.float32)
        if bp.shape!=(3074,11):raise ValueError("baseline shape")
        base_recipe=fit_block_calibration(y[cal],bp[cal],bp[cal,:10]);base=apply_block_calibration(bp[scr],bp[scr,:10],base_recipe)
        expected=float(c["baseline_scores"][str(seed)]);assert abs(metric(y[scr],base)["score"]-expected)<1e-12
        predictions[f"baseline_seed{seed}"]=base
        per,qdiag=diagnostics(y[scr],base,bp[scr]);records.append({"seed":seed,"arm":"siglip_control","metrics":metric(y[scr],base),"per_label":per,"quality_confusion":qdiag,"calibration":base_recipe})
        for source in ("paqa6_lr","paqa518_lr","paqa6_cb"):
            mix=.9*bp+.1*learned[source]
            for scope in ("quality_only","defect_only"):
                qp=mix if scope=="quality_only" else bp
                dp=bp[:,:10] if scope=="quality_only" else mix[:,:10]
                recipe=fit_block_calibration(y[cal],qp[cal],dp[cal]);b=apply_block_calibration(qp[scr],dp[scr],recipe)
                if scope=="quality_only":assert np.array_equal(b[:,:10],base[:,:10])
                else:assert np.array_equal(b[:,-1],base[:,-1])
                ms=metric(y[scr],b); raw=np.column_stack([dp[scr],qp[scr,-1]]);per,qdiag=diagnostics(y[scr],b,raw)
                rec={"seed":seed,"arm":f"sig90_{source}10_{scope}","metrics":ms,"delta_vs_baseline":ms["score"]-expected,"conditional_bootstrap1000_95":bootstrap(y[scr],b,base,20260907+seed+(0 if scope=="quality_only" else 100)),"per_label":per,"quality_confusion":qdiag,"calibration":recipe}
                records.append(rec);predictions[f'{rec["arm"]}_seed{seed}_binary']=b
    hashes={p:sha(p) for p in [a.config,c["manifest"],c["labels"],c["cache"],*c["baseline"].values(),"scripts/benchmark_3d_paqa_features.py","src/block_calibration.py","src/metrics.py"]}
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"predictions.npz",**predictions)
    (out/"results.json").write_text(json.dumps({"status":"completed","records":records,"source_sha256":hashes,"limitations":["Screen1021 has prior reuse and is not independent.","3D-PAQA Objaverse membership overlap was not exhaustively excluded; UUID namespaces provide no proof either way."]},indent=2)+"\n")
if __name__=="__main__":main()
