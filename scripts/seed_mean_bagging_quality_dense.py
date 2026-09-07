"""Fixed raw-probability two-seed bagging checks for Qwen quality and dense top8."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def qconf(y,p): return {"fp":int(((p==1)&(y==0)).sum()),"fn":int(((p==0)&(y==1)).sum()),"tp":int(((p==1)&(y==1)).sum()),"tn":int(((p==0)&(y==0)).sum())}
def evaluate(name,y,base,candidate,output,bootstrap_seed,defects_exact=False):
 a,r,t,cm=optimize_quality_blend(y[:500],base[:500]);b=enforce_quality_consistency(base[500:],a,r)>=t
 ca,cr,ct,ccm=optimize_quality_blend(y[:500],candidate[:500]);cb=enforce_quality_consistency(candidate[500:],ca,cr)>=ct
 if defects_exact and not np.array_equal(cb[:,:-1],b[:,:-1]):raise AssertionError("baseline defect binaries changed")
 rng=np.random.default_rng(bootstrap_seed);d=[]
 for _ in range(1000):
  ix=rng.integers(0,1021,1021);d.append(competition_score(y[500:][ix],cb[ix])["score"]-competition_score(y[500:][ix],b[ix])["score"])
 result={"check":name,"baseline":{"metrics":competition_score(y[500:],b),"quality_ap":float(average_precision_score(y[500:,-1],base[500:,-1])),"quality_confusion":qconf(y[500:,-1],b[:,-1]),"calibration":{"alpha":a,"rule":r,"thresholds":t.tolist(),"metrics_reused_for_threshold_selection":cm}},"candidate":{"metrics":competition_score(y[500:],cb),"quality_ap":float(average_precision_score(y[500:,-1],candidate[500:,-1])),"quality_confusion":qconf(y[500:,-1],cb[:,-1]),"calibration":{"alpha":ca,"rule":cr,"thresholds":ct.tolist(),"metrics_reused_for_threshold_selection":ccm}},"score_delta":competition_score(y[500:],cb)["score"]-competition_score(y[500:],b)["score"],"quality_f1_delta":competition_score(y[500:],cb)["quality_f1"]-competition_score(y[500:],b)["quality_f1"],"quality_ap_delta":float(average_precision_score(y[500:,-1],candidate[500:,-1])-average_precision_score(y[500:,-1],base[500:,-1])),"paired_screen_bootstrap95":np.quantile(d,[.025,.975]).tolist(),"defect_screen_binaries_exact":defects_exact}
 np.savez_compressed(output/f"{name}.npz",calibration_y=y[:500],screen_y=y[500:],baseline_probabilities=base,candidate_probabilities=candidate,baseline_binary=b,candidate_binary=cb)
 return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());out=Path(cfg["output"])
 if (out/"results.json").exists():raise FileExistsError("fresh results required")
 m=json.loads(Path(cfg["manifest"]).read_text());ids=sum((m["parts"][p]["ids"] for p in ("train","calibration","screen")),[]);expected=np.asarray(ids[1553:])
 if [len(m["parts"][p]["ids"]) for p in ("train","calibration","screen")]!=[1553,500,1021]:raise ValueError("split")
 y=pd.read_csv(cfg["labels"],dtype={"item_id":str}).set_index("item_id").loc[expected,TARGET_COLUMNS].to_numpy(np.int8)
 sig=[];qwen=[];dense_zero=[];dense_top=[];hashes={"config":sha(args.config),"manifest":sha(cfg["manifest"]),"labels":sha(cfg["labels"])}
 for seed in cfg["seeds"]:
  sp=Path(cfg["siglip_selected"][str(seed)]);qp=Path(cfg["qwen_quality"][str(seed)]);zp=Path(cfg["dense_zero"][str(seed)]);tp=Path(cfg["dense_top8"][str(seed)])
  s=np.load(sp,allow_pickle=False)["probabilities"][1553:].astype(np.float32);q=np.load(qp,allow_pickle=False);z=np.load(zp,allow_pickle=False);t=np.load(tp,allow_pickle=False)
  if q["calibration_ids"].astype(str).tolist()+q["screen_ids"].astype(str).tolist()!=expected.tolist():raise ValueError("qwen IDs")
  if z["ids"].astype(str).tolist()!=expected.tolist() or t["ids"].astype(str).tolist()!=expected.tolist() or not np.array_equal(z["labels"],y) or not np.array_equal(t["labels"],y):raise ValueError("dense IDs/labels")
  sig.append(s);qwen.append(q["quality_probability"].astype(np.float32));dense_zero.append(z["probabilities"].astype(np.float32));dense_top.append(t["probabilities"].astype(np.float32))
  for name,path in ((f"siglip_{seed}",sp),(f"qwen_{seed}",qp),(f"dense_zero_{seed}",zp),(f"dense_top8_{seed}",tp)):hashes[name]=sha(path)
 sig=np.mean(sig,axis=0,dtype=np.float32);qwen=np.mean(qwen,axis=0,dtype=np.float32);zero=np.mean(dense_zero,axis=0,dtype=np.float32);top=np.mean(dense_top,axis=0,dtype=np.float32)
 out.mkdir(parents=True,exist_ok=True);checks=[]
 for name,w in cfg["qwen_weights"].items():
  candidate=sig.copy();candidate[:,-1]=(1-w)*sig[:,-1]+w*qwen;checks.append(evaluate(name,y,sig,candidate,out,cfg["bootstrap_seed"]+int(100*w),True))
 checks.append(evaluate("dense_seedmean_top8_vs_zero",y,zero,top,out,cfg["bootstrap_seed"]+77,False))
 result={"status":"completed","protocol":"Arithmetic mean of two raw probability matrices is formed before any calibration. Each baseline/candidate receives its own calibration500-only optimize_quality_blend; screen1021 is evaluation only and binary decisions/thresholds are never averaged.","rows":{"calibration":500,"screen":1021},"checks":checks,"source_sha256":hashes};(out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
