"""CPU-only fixed update-regime check from exact cached SigLIP warm heads."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(key, "4")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, str(Path.cwd()))
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def qconf(y,p): return {"fp":int(((p==1)&(y==0)).sum()),"fn":int(((p==0)&(y==1)).sum()),"tp":int(((p==1)&(y==1)).sum()),"tn":int(((p==0)&(y==0)).sum())}
@torch.inference_mode()
def probabilities(model, features, geometry, index):
 model.eval(); return np.concatenate([model(torch.from_numpy(features[i]),torch.from_numpy(geometry[i])).sigmoid().numpy() for i in np.array_split(index,25)])

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);args=ap.parse_args();cfg=json.loads(args.config.read_text());out,models=Path(cfg["output"]),Path(cfg["models"])
 if (out/"results.json").exists() or models.exists():raise FileExistsError("fresh measured outputs required")
 started=time.monotonic();torch.set_num_threads(cfg["threads"]);torch.set_num_interop_threads(1)
 manifest=json.loads(Path(cfg["manifest"]).read_text());ids=sum((manifest["parts"][p]["ids"] for p in ("train","calibration","screen")),[])
 if [len(manifest["parts"][p]["ids"]) for p in ("train","calibration","screen")]!=[1553,500,1021] or len(ids)!=len(set(ids)):raise ValueError("fixed split")
 package=np.load(cfg["package"],allow_pickle=False);geometry=np.asarray(package["g"],dtype=np.float32);labels=np.asarray(package["y"],dtype=np.float32)
 if package["ids"].astype(str).tolist()!=ids or geometry.shape!=(3074,766):raise ValueError("package alignment")
 raw=pd.read_csv(cfg["labels"],dtype={"item_id":str}).set_index("item_id").loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 if not np.array_equal(labels,raw):raise ValueError("labels alignment")
 cache=Path(cfg["cache"]);cached_ids=pd.read_csv(cache/"train_ids.csv",dtype={"item_id":str}).item_id; pos=pd.Index(cached_ids).get_indexer(ids);source=np.load(cache/"train.npy",mmap_mode="r")
 if (pos<0).any() or not cached_ids.is_unique:raise ValueError("cache IDs")
 features=np.asarray(source[pos],dtype=np.float32)
 if features.shape!=(3074,6,2304) or not np.isfinite(features).all():raise ValueError("cache features")
 train=np.arange(1553);cal=np.arange(1553,2053);screen=np.arange(2053,3074);evaluate_index=np.r_[cal,screen]
 positive=labels[train].sum(0);pos_weight=torch.from_numpy(np.sqrt((len(train)-positive)/np.maximum(positive,1)).clip(.75,6));out.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True)
 records=[];saved={};source_hashes={"config":sha(args.config),"manifest":sha(cfg["manifest"]),"package":sha(cfg["package"]),"labels":sha(cfg["labels"]),"cache_ids":sha(cache/"train_ids.csv"),"runner":sha(__file__)}
 for seed in cfg["seeds"]:
  torch.manual_seed(seed);np.random.seed(seed);head=FrozenViewHead(2304,766)
  if seed==42:
   saved_warm=torch.load(cfg["seed42_warm_checkpoint"],map_location="cpu",weights_only=False);head.load_state_dict(saved_warm["model"]);warm_source="exact_saved_warm_head"
  else:
   warm_order=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(seed)).numpy()];warm_loader=DataLoader(TensorDataset(torch.from_numpy(features[warm_order]),torch.from_numpy(geometry[warm_order]),torch.from_numpy(labels[warm_order])),batch_size=64,shuffle=False,generator=torch.Generator().manual_seed(seed));optimizer=torch.optim.AdamW(head.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
   for _ in range(8):
    head.train()
    for x,g,y in warm_loader:
     optimizer.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(head(x,g),y,pos_weight=pos_weight);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5);optimizer.step()
    scheduler.step()
   warm_source="reconstructed_fixed8epoch_warm"
  warm=copy.deepcopy(head.state_dict());warm_p=probabilities(head,features,geometry,evaluate_index);alpha,rule,thresholds,cal_metrics=optimize_quality_blend(labels[cal],warm_p[:500]);warm_binary=enforce_quality_consistency(warm_p[500:],alpha,rule)>=thresholds;warm_metrics=competition_score(labels[screen],warm_binary)
  if seed==42:
   prior=np.load(cfg["seed42_cached_warm_predictions"],allow_pickle=False)
   if not np.array_equal(warm_p,prior["probabilities"]):raise AssertionError("exact saved warm CPU parity failed")
  records.append({"seed":seed,"arm":"warm","warm_source":warm_source,"metrics":warm_metrics,"quality_ap":float(average_precision_score(labels[screen,-1],warm_p[500:,-1])),"quality_confusion":qconf(labels[screen,-1],warm_binary[:,-1]),"calibration":{"alpha":alpha,"rule":rule,"thresholds":thresholds.tolist(),"metrics_reused_for_threshold_selection":cal_metrics}});saved[f"warm_p_seed{seed}"]=warm_p;saved[f"warm_binary_seed{seed}"]=warm_binary
  fixed_order=train[torch.randperm(len(train),generator=torch.Generator().manual_seed(seed)).numpy()]
  for arm,recipe in cfg["arms"].items():
   if time.monotonic()-started>cfg["deadline_seconds"]:raise TimeoutError("projection/execution budget exceeded")
   model=FrozenViewHead(2304,766);model.load_state_dict(warm);torch.manual_seed(seed);np.random.seed(seed);loader=DataLoader(TensorDataset(torch.from_numpy(features[fixed_order]),torch.from_numpy(geometry[fixed_order]),torch.from_numpy(labels[fixed_order])),batch_size=recipe["batch_size"],shuffle=False,generator=torch.Generator().manual_seed(seed));optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);optimizer.zero_grad(set_to_none=True);updates=0;history=[]
   for step,(x,g,y) in enumerate(loader):
    group_start=(step//recipe["accumulation"])*recipe["accumulation"];group_end=min(group_start+recipe["accumulation"],len(loader))
    # Exact row denominator, including the final partial batch and final accumulation window.
    start_row=group_start*recipe["batch_size"];end_row=min(group_end*recipe["batch_size"],len(fixed_order));window_rows=end_row-start_row
    loss=nn.functional.binary_cross_entropy_with_logits(model(x,g),y,pos_weight=pos_weight)
    (loss*len(x)/window_rows).backward()
    if (step+1)%recipe["accumulation"]==0 or step+1==len(loader):
     nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1
    history.append({"step":step+1,"rows":len(x),"loss":float(loss.detach()),"window_rows":window_rows})
   if sum(x["rows"] for x in history)!=1553 or updates!=recipe["expected_updates"]:raise AssertionError("row/update contract")
   p=probabilities(model,features,geometry,evaluate_index);a,r,t,cm=optimize_quality_blend(labels[cal],p[:500]);binary=enforce_quality_consistency(p[500:],a,r)>=t;metrics=competition_score(labels[screen],binary);checkpoint=models/f"{arm}_seed{seed}.pt";torch.save({"model":model.state_dict(),"warm_source":warm_source,"fixed_order":fixed_order,"optimizer_steps":updates,"config":cfg},checkpoint)
   record={"seed":seed,"arm":arm,"training":{"batch_size":recipe["batch_size"],"accumulation":recipe["accumulation"],"optimizer_steps":updates,"fixed_order_exact_for_both_arms":True,"final_batch_rows":history[-1]["rows"],"final_window_rows":history[-1]["window_rows"]},"metrics":metrics,"score_delta_vs_warm":metrics["score"]-warm_metrics["score"],"quality_f1_delta_vs_warm":metrics["quality_f1"]-warm_metrics["quality_f1"],"quality_ap":float(average_precision_score(labels[screen,-1],p[500:,-1])),"quality_confusion":qconf(labels[screen,-1],binary[:,-1]),"calibration":{"alpha":a,"rule":r,"thresholds":t.tolist(),"metrics_reused_for_threshold_selection":cm},"model_sha256":sha(checkpoint)};records.append(record);saved[f"{arm}_p_seed{seed}"]=p;saved[f"{arm}_binary_seed{seed}"]=binary
   np.savez_compressed(out/f"{arm}_seed{seed}.npz",ids=np.asarray(ids)[evaluate_index],labels=labels[evaluate_index],probabilities=p,screen_binary=binary,alpha=a,rule=r,thresholds=t)
   (out/"partial_results.json").write_text(json.dumps({"status":"running_or_interrupted","records":records,"elapsed_seconds":time.monotonic()-started},indent=2)+"\n")
 np.savez_compressed(out/"predictions.npz",ids=np.asarray(ids)[evaluate_index],labels=labels[evaluate_index],**saved)
 paired=[]
 for arm in cfg["arms"]:
  deltas=[]
  for seed in cfg["seeds"]:
   base=saved[f"warm_binary_seed{seed}"];candidate=saved[f"{arm}_binary_seed{seed}"];rng=np.random.default_rng(cfg["bootstrap_seed"]+seed);sample=[]
   for _ in range(cfg["bootstrap_draws"]):
    draw=rng.integers(0,1021,1021);sample.append(competition_score(labels[screen][draw],candidate[draw])["score"]-competition_score(labels[screen][draw],base[draw])["score"])
   deltas.append({"seed":seed,"paired_bootstrap95":np.quantile(sample,[.025,.975]).tolist()})
  paired.append({"arm":arm,"per_seed":deltas,"mean_score_delta":float(np.mean([next(x for x in records if x["arm"]==arm and x["seed"]==s)["score_delta_vs_warm"] for s in cfg["seeds"]]))})
 result={"status":"completed","protocol":"CPU cached SigLIP2304+geometry766 only. Fixed8epoch warm head, then one predeclared head-only extra epoch compares microbatch1/acc4 (389 updates) with microbatch1/acc64 (25 updates); forward/dropout shape is held at microbatch1 while accumulation/update count change together.","rows":{"train":1553,"calibration":500,"screen":1021},"records":records,"paired":paired,"source_sha256":source_hashes,"elapsed_seconds":time.monotonic()-started};(out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
