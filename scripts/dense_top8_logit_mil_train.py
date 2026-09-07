"""Matched CPU top-8 cell-logit MIL and zero-spatial control on fixed cache."""
from __future__ import annotations
import argparse, hashlib, json, os, resource, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(key, "4")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, str(Path.cwd()))
from scripts.screen_feature_ideas import masked_geometry
from src.config import TARGET_COLUMNS
from src.dense_topk_mil import DenseTopKLogitHead
from src.metrics import competition_score, enforce_quality_consistency, optimize_quality_blend
from src.single19_dense import align_fixed_ids
from src.tabular_pipeline import FeatureCleaner, assemble, cleaned_geometry

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Rows(Dataset):
 def __init__(self, indices, global_features, geometry, dense, occupancy, targets): self.indices,self.global_features,self.geometry,self.dense,self.occupancy,self.targets=indices,global_features,geometry,dense,occupancy,targets
 def __len__(self): return len(self.indices)
 def __getitem__(self, index):
  i=self.indices[index]
  return tuple(torch.from_numpy(np.array(value[i], dtype=np.float32)) for value in (self.global_features,self.geometry,self.dense,self.occupancy,self.targets))

@torch.inference_mode()
def predict(model, loader, zero):
 model.eval(); values=[]
 for views, geometry, dense, occupancy, _ in loader: values.append(model(views,geometry,dense,occupancy,zero_spatial=zero).sigmoid().numpy())
 return np.concatenate(values)

def confusion(truth, prediction):
 return {"fp":int(((prediction==1)&(truth==0)).sum()),"fn":int(((prediction==0)&(truth==1)).sum()),"tp":int(((prediction==1)&(truth==1)).sum()),"tn":int(((prediction==0)&(truth==0)).sum())}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); args=ap.parse_args(); cfg=json.loads(args.config.read_text())
 out,models=Path(cfg["output"]),Path(cfg["models"])
 if (out/"results.json").exists() or models.exists(): raise FileExistsError("fresh output/models required")
 torch.set_num_threads(cfg["threads"]); torch.set_num_interop_threads(1); started=time.monotonic()
 cache=Path(cfg["cache"]); meta=json.loads((cache/"complete.json").read_text()); manifest_path=Path(cfg["manifest"]); manifest=json.loads(manifest_path.read_text())
 ids=pd.read_csv(cache/"ids.csv",dtype={"item_id":str}).item_id.tolist(); tr,cal,screen=[np.array(v) for v in align_fixed_ids(ids,[manifest["parts"][p]["ids"] for p in ("train","calibration","screen")])]
 if [len(x) for x in (tr,cal,screen)]!=[1553,500,1021] or not meta["complete_fixed_screen"]: raise ValueError("fixed split/cache contract")
 labels_path=Path(cfg["labels"]); y=pd.read_csv(labels_path,dtype={"item_id":str}).set_index("item_id").loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
 global_features=np.load(cache/"global.npy",mmap_mode="r"); dense=np.load(cache/"spatial.npy",mmap_mode="r"); occupancy=np.load(cache/"occupancy.npy",mmap_mode="r")
 if global_features.shape!=(3074,6,2304) or dense.shape!=(3074,6,64,1152) or occupancy.shape!=(3074,6,64): raise ValueError("dense dimensions")
 if not np.isfinite(dense[tr[:16]]).all() or not np.isfinite(global_features[tr[:16]]).all() or not ((occupancy[tr[:16]]>=0).all() and (occupancy[tr[:16]]<=1).all()): raise ValueError("dense finite/range probe")
 base_cache=Path(meta["base_cache"]); base_ids=pd.read_csv(base_cache/"train_ids.csv",dtype={"item_id":str}).item_id.to_numpy(); base_positions=pd.Index(base_ids).get_indexer(ids); base_global=np.load(base_cache/"train.npy",mmap_mode="r")
 if (base_positions<0).any() or not np.array_equal(base_ids[base_positions],np.asarray(ids)): raise ValueError("full global ID alignment")
 for start in range(0,len(ids),64):
  if not np.array_equal(global_features[start:start+64],base_global[base_positions[start:start+64]]): raise ValueError("cached global values diverge from base cache")
 root=Path("data/AIC_data"); frame,_,_=assemble(root,"train"); frame=cleaned_geometry(frame).loc[ids]; cleaner=FeatureCleaner().fit(frame.iloc[tr]); frame=cleaner.transform(frame); median=frame.iloc[tr].median().fillna(0); geometry=frame.fillna(median).to_numpy(np.float32); mean=geometry[tr].mean(0); std=geometry[tr].std(0).clip(1e-6); geometry=np.clip((geometry-mean)/std,-10,10); selected=json.loads(Path(cfg["geometry_selection"]).read_text())["columns"]; geometry=masked_geometry(geometry,cleaner.columns,selected)
 positive=y[tr].sum(0); pos_weight=torch.from_numpy(np.sqrt((len(tr)-positive)/np.maximum(positive,1)).clip(.75,6)); out.mkdir(parents=True,exist_ok=True); models.mkdir(parents=True)
 records=[]; source={"config":sha(args.config),"manifest":sha(manifest_path),"labels":sha(labels_path),"runner":sha(__file__),"head":sha("src/dense_topk_mil.py"),"cache_metadata":sha(cache/"complete.json"),"cache_ids":sha(cache/"ids.csv"),"base_global_ids":sha(base_cache/"train_ids.csv")}
 for seed in cfg["seeds"]:
  for variant in cfg["variants"]:
   if time.monotonic()-started>cfg["deadline_seconds"]: raise TimeoutError("deadline")
   torch.manual_seed(seed); np.random.seed(seed); zero=variant=="zero"; model=DenseTopKLogitHead(2304,geometry.shape[-1],1152,top_k=8); optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg["epochs"])
   def loader(indices,shuffle=False): return DataLoader(Rows(indices,global_features,geometry,dense,occupancy,y),batch_size=cfg["batch_size"],shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(seed))
   train,valid=loader(tr,True),loader(np.r_[cal,screen]); history=[]; arm_started=time.monotonic()
   for epoch in range(cfg["epochs"]):
    model.train(); losses=[]; epoch_started=time.monotonic()
    for views,geo,cell,occ,target in train:
     optimizer.zero_grad(set_to_none=True); logits=model(views,geo,cell,occ,zero_spatial=zero); loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight)
     if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
     loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); optimizer.step(); losses.append(float(loss.detach()))
    scheduler.step(); history.append({"epoch":epoch+1,"loss":float(np.mean(losses)),"seconds":time.monotonic()-epoch_started})
   probabilities=predict(model,valid,zero); alpha,rule,thresholds,cal_metrics=optimize_quality_blend(y[cal],probabilities[:500]); binary=enforce_quality_consistency(probabilities[500:],alpha,rule)>=thresholds; metrics=competition_score(y[screen],binary)
   checkpoint=models/f"{variant}_{seed}.pt"; torch.save({"model":model.state_dict(),"seed":seed,"variant":variant,"top_k":8,"metrics":metrics,"alpha":alpha,"rule":rule,"thresholds":thresholds},checkpoint)
   np.savez_compressed(out/f"{variant}_{seed}.npz",probabilities=probabilities,screen_binary=binary,ids=np.asarray(ids)[np.r_[cal,screen]],labels=y[np.r_[cal,screen]],thresholds=thresholds,alpha=alpha,rule=rule)
   per_label_ap={target:float(average_precision_score(y[screen,j],probabilities[500:,j])) for j,target in enumerate(TARGET_COLUMNS)}
   record={"seed":seed,"variant":variant,"metrics":metrics,"quality_average_precision":per_label_ap["OUTPUT:quality"],"per_label_average_precision":per_label_ap,"quality_confusion":confusion(y[screen,-1],binary[:,-1]),"calibration":{"method":"optimize_quality_blend","alpha":alpha,"rule":rule,"thresholds":thresholds.tolist(),"metrics_reused_for_threshold_selection":cal_metrics},"history":history,"seconds":time.monotonic()-arm_started,"peak_rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,"model_sha256":sha(checkpoint)}; records.append(record)
   (out/"partial_results.json").write_text(json.dumps({"status":"running_or_interrupted","records":records,"seconds":time.monotonic()-started},indent=2)+"\n"); print(json.dumps({"seed":seed,"variant":variant,"metrics":metrics,"ap":record["quality_average_precision"]}),flush=True)
 paired=[]
 for seed in cfg["seeds"]:
  zero=np.load(out/f"zero_{seed}.npz",allow_pickle=False)["screen_binary"]; candidate=np.load(out/f"top8_{seed}.npz",allow_pickle=False)["screen_binary"]; rng=np.random.default_rng(cfg["bootstrap_seed"]+seed); deltas=[]
  for _ in range(cfg["bootstrap_draws"]):
   draw=rng.integers(0,len(screen),len(screen)); deltas.append(competition_score(y[screen][draw],candidate[draw])["score"]-competition_score(y[screen][draw],zero[draw])["score"])
  base=next(x for x in records if x["seed"]==seed and x["variant"]=="zero"); cand=next(x for x in records if x["seed"]==seed and x["variant"]=="top8"); paired.append({"seed":seed,"score_delta":cand["metrics"]["score"]-base["metrics"]["score"],"quality_f1_delta":cand["metrics"]["quality_f1"]-base["metrics"]["quality_f1"],"quality_average_precision_delta":cand["quality_average_precision"]-base["quality_average_precision"],"paired_screen_bootstrap95":np.quantile(deltas,[.025,.975]).tolist()})
 result={"status":"completed","protocol":"Matched zero-spatial control and top8 foreground-masked per-cell 11-logit mean residual; fixed8epochs/batch64/seeds42,43, CPU4, calibration500 only.","rows":{"train":1553,"calibration":500,"screen":1021},"cached_full_global_alignment":{"base_cache":str(base_cache),"ids_exact":True,"values_exact":True,"shape":[3074,6,2304],"dtype":"float16"},"records":records,"paired":paired,"mean_score_delta":float(np.mean([x["score_delta"] for x in paired])),"source_sha256":source,"elapsed_seconds":time.monotonic()-started,"memory_limit_bytes":cfg["memory_limit_bytes"]}; (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__": main()
