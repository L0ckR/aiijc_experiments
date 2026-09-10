"""CPU nested outer-fold quality router over seven existing experts.

The root-owned input loader is responsible for all source lineage and produces
only label-free arrays.  This runner reads labels in dev, cal, then held stages.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from scripts.train_nested_stack7_distill_r01 import fixed_orders, read_labels, sha, write_json
from src.block_calibration_v2 import apply_block_calibration_v2
from src.calibration_thresholds import optimize_f1_thresholds
from src.conditional_expert_router_r01 import ConditionalExpertRouter, FeatureStandardizer, expected_loss, hard_probability, soft_probability
from src.expert_router_inputs_r01 import load_inputs, recheck_inputs
from src.metrics import competition_score
from src.nested_seven_contract import ids_sha256

ARMS=("global","score_only","context"); SEEDS=(42,43); FEATURE_DIM=2468

def _json(path): return json.loads(Path(path).read_text())
def _sha_bytes(value): return hashlib.sha256(value).hexdigest()

def validate_config(c):
    recipe={"seeds":[42,43],"arms":list(ARMS),"epochs":40,"batch_size":256,"learning_rate":.003,"weight_decay":.05,"gradient_clip":5.,"threads":4,"bootstrap_replicates":2000}
    required={"id","output","models","labels","recipe","input_sha256","splits","jobs_index","parent_results","parent_predictions","parent_audit","meta_models","visual_cache","visual_ids","visual_config","visual_complete","geometry","raw87_columns","protocol"}
    if set(c)!=required or c["id"]!="20260910_conditional_expert_router_r01" or c["recipe"]!=recipe or not c["input_sha256"]:
        raise ValueError("fixed config schema/recipe")
    recheck_inputs(c)

def _validate_inputs(x):
    required={"plan","sources","baseline_binary","baseline_probability","outers"}
    if set(x)!=required or len(x["outers"])!=3: raise ValueError("input-loader keys")
    binary=np.asarray(x["baseline_binary"]);prob=np.asarray(x["baseline_probability"])
    if binary.shape!=(8964,11) or binary.dtype!=np.int8 or not np.isin(binary,[0,1]).all() or prob.shape!=(8964,11) or prob.dtype!=np.float64 or not np.isfinite(prob).all() or (prob<0).any() or (prob>1).any(): raise ValueError("baseline arrays")
    seen=[]
    for outer in x["outers"]:
        needed={"outer","dev_ids","cal_ids","held_ids","features","expert_quality","baseline_cal_q","baseline_held_q","baseline_recipe","held_positions","inner_id"}
        if set(outer)!=needed: raise ValueError("outer input keys")
        dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")]; n=len(dev)+len(cal)+len(held)
        f,e=np.asarray(outer["features"]),np.asarray(outer["expert_quality"])
        if f.shape!=(n,FEATURE_DIM) or f.dtype!=np.float64 or not np.isfinite(f).all() or e.shape!=(n,7) or e.dtype!=np.float64 or not np.isfinite(e).all() or (e<0).any() or (e>1).any() or np.asarray(outer["inner_id"]).shape!=(len(dev),): raise ValueError("outer feature/expert shape")
        hp=np.asarray(outer["held_positions"])
        if hp.shape!=(len(held),) or hp.dtype!=np.int64 or (hp<0).any() or (hp>=8964).any() or len(set(hp.tolist()))!=len(hp): raise ValueError("held positions")
        if np.asarray(outer["baseline_cal_q"]).shape!=(len(cal),11) or np.asarray(outer["baseline_held_q"]).shape!=(len(held),11): raise ValueError("baseline outer raw shape")
        seen.extend(hp.tolist())
    if len(seen)!=8964 or len(set(seen))!=8964: raise ValueError("outer held coverage")

def _context(features,arm):
    if arm=="global": return np.zeros_like(features,dtype=np.float32)
    if arm=="score_only":
        value=features.copy();value[:,77:]=0;return value
    if arm=="context": return features
    raise ValueError("router arm")

def _weights(model,context):
    model.eval()
    with torch.inference_mode(): return model(torch.from_numpy(np.asarray(context,np.float32))).numpy().astype(np.float64)

def _predictions(weights,experts):
    w=np.asarray(weights,np.float64); e=np.asarray(experts,np.float64)
    if w.shape!=e.shape or w.ndim!=2 or w.shape[1]!=7 or not np.isfinite(w).all() or not np.isfinite(e).all() or (w<0).any() or (e<0).any() or (e>1).any() or not np.allclose(w.sum(1),1,atol=1e-6,rtol=0):raise ValueError("routing arrays")
    index=np.argmax(w,axis=1).astype(np.int64)
    # Preserve the original float64 source value. Normalize softmax roundoff only for the convex sum.
    hard=e[np.arange(len(e)),index]
    soft=np.clip(((w/w.sum(1,keepdims=True))*e).sum(1),e.min(1),e.max(1))  # roundoff-only convex-hull clamp
    return hard,soft,index

def _quality_stats(y,raw,binary):
    y=np.asarray(y,np.int8);b=np.asarray(binary,np.int8);tp=int(((y==1)&(b==1)).sum());fp=int(((y==0)&(b==1)).sum());fn=int(((y==1)&(b==0)).sum());den=2*tp+fp+fn;f1=0. if den==0 else 2*tp/den
    p=np.clip(np.asarray(raw,np.float64),1e-5,1-1e-5);logloss=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean())
    return {"f1":f1,"ap":float(average_precision_score(y,raw)) if y.sum() else 0.,"logloss":logloss,"tp":tp,"fp":fp,"fn":fn}

def _route_stats(weights,index):
    w=np.asarray(weights,np.float64);count=np.bincount(index,minlength=7).astype(int).tolist();entropy=-(w*np.log(np.clip(w,1e-12,1))).sum(1);sort=np.sort(w,axis=1)
    return {"hard_selection_counts":count,"mean_entropy":float(entropy.mean()),"mean_margin":float((sort[:,-1]-sort[:,-2]).mean())}

def _bootstrap(y,candidate,base,fold,seed):
    rng=np.random.default_rng(seed); values=[]
    groups=[np.flatnonzero(fold==outer) for outer in range(3)]
    def f1(truth,bits):
        tp=np.count_nonzero((truth==1)&(bits==1));fp=np.count_nonzero((truth==0)&(bits==1));fn=np.count_nonzero((truth==1)&(bits==0));return 2*tp/max(2*tp+fp+fn,1)
    for _ in range(2000):
        take=np.concatenate([rng.choice(group,len(group),replace=True) for group in groups])
        values.append(f1(y[take],candidate[take])-f1(y[take],base[take]))
    ci=np.quantile(values,[.025,.975])
    return {"bootstrap_reps":2000,"bootstrap_seed":seed,"quality_f1_delta_ci95":ci.tolist(),"score_delta_ci95":(10*ci).tolist()}

def _recheck(c,path,digest):
    if _sha_bytes(path.read_bytes())!=digest: raise ValueError("config TOCTOU")
    validate_config(c)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True);ap.add_argument("--preflight",action="store_true");args=ap.parse_args();config_bytes=args.config.read_bytes();c=json.loads(config_bytes);cfg_sha=_sha_bytes(config_bytes);validate_config(c)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    # The input loader performs pin and lineage validation before the first label read.
    inputs=load_inputs(c);_validate_inputs(inputs)
    if args.preflight:
        print(json.dumps({"status":"passed","labels_parsed":False,"models_created":False,"rows":[{"outer":o["outer"],"dev":len(o["dev_ids"]),"cal":len(o["cal_ids"]),"held":len(o["held_ids"])} for o in inputs["outers"]],"features":2468,"all84producer_predictions_reconstructed":True,"all3_parent_raw_binary_replays_exact":True,"config_sha256":cfg_sha}));return
    out,models=Path(c["output"]),Path(c["models"])
    if out.exists() or models.exists(): raise FileExistsError("fresh output/models")
    out.mkdir(parents=True);models.mkdir(parents=True)
    write_json(out/"inputs_before_labels.json",{"sources":inputs["sources"],"config_sha256":cfg_sha,"outers":[{"outer":o["outer"],"dev_ids":o["dev_ids"],"cal_ids":o["cal_ids"],"held_ids":o["held_ids"],"feature_sha256":hashlib.sha256(np.ascontiguousarray(o["features"]).tobytes()).hexdigest(),"expert_quality_sha256":hashlib.sha256(np.ascontiguousarray(o["expert_quality"]).tobytes()).hexdigest()} for o in inputs["outers"]]})
    started=time.monotonic();all_raw={};runs=[];analytic=[];outer_runtime=[]
    # Fit stage: only own outer dev labels are consulted; every raw cal/held prediction is frozen before calibration.
    for outer in inputs["outers"]:
        number=int(outer["outer"]);dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")]; ydev=read_labels(c["labels"],dev)[:,-1].astype(np.int8);n_dev=len(dev);features=np.asarray(outer["features"],np.float64);experts=np.asarray(outer["expert_quality"],np.float64)
        scaler=FeatureStandardizer(FEATURE_DIM).fit(features[:n_dev]);standard=scaler.transform(features);contexts={arm:_context(standard,arm) for arm in ARMS}
        analytic_losses=-(ydev[:,None]*np.log(np.clip(experts[:n_dev],1e-5,1-1e-5))+(1-ydev[:,None])*np.log1p(-np.clip(experts[:n_dev],1e-5,1-1e-5))).mean(0);best=int(np.argmin(analytic_losses));analytic.append({"outer":number,"dev_ids_sha256":ids_sha256(dev),"mean_dev_bce":analytic_losses.tolist(),"expert_index":best})
        analytic_q=experts[n_dev:,best];all_raw[f"o{number}_analytic_raw"]=analytic_q
        for seed in SEEDS:
            orders=fixed_orders(seed,n_dev,40);op=out/f"o{number}_seed{seed}_orders.npz";np.savez_compressed(op,**{f"epoch{i+1}":v for i,v in enumerate(orders)})
            prototype=ConditionalExpertRouter(FEATURE_DIM);initial=copy.deepcopy(prototype.state_dict());ip=models/f"o{number}_initial_seed{seed}.pt";torch.save(initial,ip)
            for arm in ARMS:
                model=ConditionalExpertRouter(FEATURE_DIM);model.load_state_dict(initial,strict=True);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.05);losses=[];updates=0;beg=time.monotonic()
                context,expert_dev=contexts[arm][:n_dev],experts[:n_dev]
                for epoch,order in enumerate(orders,1):
                    model.train();epoch_losses=[]
                    for start in range(0,n_dev,256):
                        take=order[start:start+256];weights=model(torch.from_numpy(context[take]));loss=expected_loss(weights,torch.from_numpy(expert_dev[take]),torch.from_numpy(ydev[take]))
                        if not torch.isfinite(loss): raise FloatingPointError("router loss")
                        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();updates+=1;epoch_losses.append(float(loss.detach()))
                    losses.append(float(np.mean(epoch_losses)))
                    if epoch%10==0:write_json(out/"progress.json",{"outer":number,"seed":seed,"arm":arm,"epoch":epoch,"updates":updates,"elapsed_seconds":time.monotonic()-started})
                if updates!=40*((n_dev+255)//256): raise AssertionError("router update count")
                checkpoint=models/f"o{number}_{arm}_seed{seed}.pt";torch.save({"model":model.state_dict(),"outer":number,"seed":seed,"arm":arm,"epochs":40,"updates":updates,"training_ids":dev,"calibration_ids":cal,"held_ids":held,"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"preprocessing":scaler.state_dict(),"initial_sha256":sha(ip),"orders_sha256":sha(op),"source_order":inputs["sources"],"config_sha256":cfg_sha},checkpoint)
                weights=_weights(model,contexts[arm][n_dev:]);hard,soft,index=_predictions(weights,experts[n_dev:]);replay=ConditionalExpertRouter(FEATURE_DIM);replay.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=False)["model"],strict=True);rw=_weights(replay,contexts[arm][n_dev:]);rh,rs,ri=_predictions(rw,experts[n_dev:])
                if not(np.array_equal(weights,rw) and np.array_equal(hard,rh) and np.array_equal(soft,rs) and np.array_equal(index,ri)): raise AssertionError("router checkpoint replay")
                key=f"o{number}_{arm}_seed{seed}";all_raw[key+"_weights"]=weights;all_raw[key+"_hard_index"]=index;all_raw[key+"_hard_raw"]=hard;all_raw[key+"_soft_raw"]=soft
                runs.append({"outer":number,"seed":seed,"arm":arm,"checkpoint":str(checkpoint),"checkpoint_sha256":sha(checkpoint),"training_ids_sha256":ids_sha256(dev),"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held),"initial_sha256":sha(ip),"orders_sha256":sha(op),"updates":updates,"cpu_replay_exact":True,"training_seconds":time.monotonic()-beg,"loss_history":losses})
        outer_runtime.append({"outer":number,"dev":len(dev),"cal":len(cal),"held":len(held)})
    raw_path=out/"raw_all_eighteen_before_calibration_labels.npz";np.savez_compressed(raw_path,**all_raw);runs_path=out/"training_runs_before_calibration.json";write_json(runs_path,runs);analytic_path=out/"analytic_global_expert_before_calibration.json";write_json(analytic_path,analytic);raw_sha,runs_sha,analytic_sha=sha(raw_path),sha(runs_path),sha(analytic_path);write_json(out/"raw_complete_before_calibration_labels.json",{"status":"completed","raw_sha256":raw_sha,"runs_sha256":runs_sha,"analytic_sha256":analytic_sha,"fits":18,"config_sha256":cfg_sha})
    # Calibration stage: thresholds for each candidate and analytic control, all before held labels.
    _recheck(c,args.config,cfg_sha);recipes=[];binary={};base_bits={};cal_records=[]
    for outer in inputs["outers"]:
        number=int(outer["outer"]);dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")];ycal=read_labels(c["labels"],cal);ncal=len(cal);base_cal=np.asarray(outer["baseline_cal_q"],np.float64);base_held=np.asarray(outer["baseline_held_q"],np.float64);recipe=outer["baseline_recipe"]
        baseline=np.concatenate((apply_block_calibration_v2(base_cal,base_cal[:,:10],recipe),apply_block_calibration_v2(base_held,base_held[:,:10],recipe)))
        expected=np.asarray(inputs["baseline_binary"])[np.asarray(outer["held_positions"],np.int64)]
        if not np.array_equal(baseline[ncal:],expected): raise AssertionError("saved baseline recipe/bits")
        base_bits[number]=baseline[ncal:];cal_records.append({"outer":number,"baseline_recipe":recipe,"baseline_held_bits_exact":True})
        names=[("analytic",all_raw[f"o{number}_analytic_raw"])] + [(f"{arm}_seed{seed}_{kind}",all_raw[f"o{number}_{arm}_seed{seed}_{kind}_raw"]) for seed in SEEDS for arm in ARMS for kind in ("hard","soft")]
        for name,value in names:
            threshold=float(optimize_f1_thresholds(ycal[:,-1:],value[:ncal,None])[0]);bits=(value>=threshold).astype(np.int8);binary[f"o{number}_{name}_binary"]=bits;recipes.append({"outer":number,"name":name,"quality_threshold":threshold,"calibration_ids_sha256":ids_sha256(cal),"held_ids_sha256":ids_sha256(held)})
    bin_path=out/"recipes_binaries_before_held_labels.npz";np.savez_compressed(bin_path,**binary);recipe_path=out/"calibration_recipes.json";write_json(recipe_path,recipes);bin_sha,recipe_sha=sha(bin_path),sha(recipe_path);write_json(out/"recipes_complete_before_held_labels.json",{"status":"completed","raw_sha256":raw_sha,"binaries_sha256":bin_sha,"recipes_sha256":recipe_sha,"config_sha256":cfg_sha})
    # Fail closed on persisted staging artifacts before opening own-held labels.
    for path,digest in ((raw_path,raw_sha),(runs_path,runs_sha),(analytic_path,analytic_sha),(bin_path,bin_sha),(recipe_path,recipe_sha)):
        if sha(path)!=digest:raise AssertionError("pre-held artifact drift")
    # Held metrics use direct routed quality bits and exact saved Stack7 defect bits.
    _recheck(c,args.config,cfg_sha);pooled_y=[];pooled_fold=[];pooled={name:[] for name in ("baseline","analytic",*[f"{arm}_seed{seed}_{kind}" for seed in SEEDS for arm in ARMS for kind in ("hard","soft")])};per_outer={};comparisons=[]
    for outer in inputs["outers"]:
        number=int(outer["outer"]);dev,cal,held=[list(map(str,outer[k])) for k in ("dev_ids","cal_ids","held_ids")];yh=read_labels(c["labels"],held);ncal=len(cal);row={"baseline":_quality_stats(yh[:,-1],np.asarray(outer["baseline_held_q"],np.float64)[:,-1],base_bits[number][:,-1])}
        candidate_names=["analytic",*[f"{arm}_seed{seed}_{kind}" for seed in SEEDS for arm in ARMS for kind in ("hard","soft")]]
        for name in candidate_names:
            if name=="analytic": raw=all_raw[f"o{number}_analytic_raw"][ncal:];index=np.full(len(held),next(x["expert_index"] for x in analytic if x["outer"]==number),np.int64);weights=None
            else:
                arm,seed_token,kind=name.rsplit("_",2);seed=int(seed_token.removeprefix("seed"));raw=all_raw[f"o{number}_{arm}_seed{seed}_{kind}_raw"][ncal:];index=all_raw[f"o{number}_{arm}_seed{seed}_hard_index"][ncal:];weights=all_raw[f"o{number}_{arm}_seed{seed}_weights"][ncal:]
            bits=binary[f"o{number}_{name}_binary"][ncal:];row[name]=_quality_stats(yh[:,-1],raw,bits)
            final=np.column_stack((base_bits[number][:,:10],bits));row[name]["full_score"]=competition_score(yh,final)
            if weights is not None: row[name]["routing"]= _route_stats(weights,index)
            row[name]["rescued_errors"]=int(((base_bits[number][:,-1]!=yh[:,-1])&(bits==yh[:,-1])).sum());row[name]["lost_errors"]=int(((base_bits[number][:,-1]==yh[:,-1])&(bits!=yh[:,-1])).sum())
        per_outer[str(number)]=row;pooled_y.append(yh[:,-1]);pooled_fold.extend([number]*len(held));pooled["baseline"].append(base_bits[number][:,-1]);pooled["analytic"].append(binary[f"o{number}_analytic_binary"][ncal:])
        for seed in SEEDS:
            for arm in ARMS:
                for kind in ("hard","soft"): pooled[f"{arm}_seed{seed}_{kind}"].append(binary[f"o{number}_{arm}_seed{seed}_{kind}_binary"][ncal:])
    # Assemble canonical 8964 arrays, including real raw scores for AP/logloss.
    global_y=np.empty((8964,11),np.int8);fold=np.empty(8964,np.int8)
    global_raw={name:np.empty(8964,np.float64) for name in pooled}
    global_bits={name:inputs["baseline_binary"].copy() for name in pooled}
    for outer in inputs["outers"]:
        number=outer["outer"];pos=outer["held_positions"];ncal=len(outer["cal_ids"])
        global_y[pos]=read_labels(c["labels"],outer["held_ids"]);fold[pos]=number
        global_raw["baseline"][pos]=outer["baseline_held_q"][:,-1]
        for name in pooled:
            if name=="baseline":continue
            if name=="analytic":raw=all_raw[f"o{number}_analytic_raw"][ncal:]
            else:
                arm,seed_token,kind=name.rsplit("_",2);raw=all_raw[f"o{number}_{arm}_{seed_token}_{kind}_raw"][ncal:]
            global_raw[name][pos]=raw
            global_bits[name][pos,-1]=binary[f"o{number}_{name}_binary"][ncal:]
    pooled_metrics={}
    baseline_score=competition_score(global_y,global_bits["baseline"])
    if abs(baseline_score["score"]-14.252818100693684)>1e-12:raise AssertionError("exact14.252818baseline")
    for name in pooled:
        if not np.array_equal(global_bits[name][:,:10],global_bits["baseline"][:,:10]):raise AssertionError("defectbits drift")
        pooled_metrics[name]=_quality_stats(global_y[:,-1],global_raw[name],global_bits[name][:,-1])
        full=competition_score(global_y,global_bits[name]);pooled_metrics[name]["full_score"]=full
        pooled_metrics[name]["score_delta_vs_stack7"]=full["score"]-baseline_score["score"]
        if abs(pooled_metrics[name]["score_delta_vs_stack7"]-10*(pooled_metrics[name]["f1"]-baseline_score["quality_f1"]))>1e-12:raise AssertionError("quality-only delta")
        truth=global_y[:,-1];ref=global_bits["baseline"][:,-1];bits=global_bits[name][:,-1]
        pooled_metrics[name]["rescued_errors"]=int(((ref!=truth)&(bits==truth)).sum())
        pooled_metrics[name]["lost_errors"]=int(((ref==truth)&(bits!=truth)).sum())
    y=global_y[:,-1]
    for seed in SEEDS:
        for candidate,base in ((f"context_seed{seed}_hard","baseline"),(f"context_seed{seed}_hard",f"score_only_seed{seed}_hard"),(f"score_only_seed{seed}_hard",f"global_seed{seed}_hard"),(f"context_seed{seed}_soft","baseline")):
            a,b=pooled_metrics[candidate],pooled_metrics[base];comparisons.append({"seed":seed,"comparison":f"{candidate}-{base}","quality_f1_delta":a["f1"]-b["f1"],"score_delta":10*(a["f1"]-b["f1"]),**_bootstrap(y,global_bits[candidate][:,-1],global_bits[base][:,-1],fold,20260910+seed+len(comparisons))})
    np.savez_compressed(out/"predictions.npz",item_id=np.asarray(inputs["plan"]["item_ids"]),labels=global_y,outer_fold=fold,**{k+"_full_binary":v for k,v in global_bits.items()},**{k+"_quality_raw":v for k,v in global_raw.items()},**all_raw,**binary);_recheck(c,args.config,cfg_sha)
    for path,digest in ((raw_path,raw_sha),(runs_path,runs_sha),(analytic_path,analytic_sha),(bin_path,bin_sha),(recipe_path,recipe_sha)):
        if sha(path)!=digest: raise AssertionError("staged artifact drift")
    for run in runs:
        if sha(run["checkpoint"])!=run["checkpoint_sha256"]: raise AssertionError("checkpoint drift")
    write_json(out/"results.json",{"status":"completed","fits":18,"outer_rows":outer_runtime,"per_outer":per_outer,"pooled_quality":pooled_metrics,"comparisons":comparisons,"raw_sha256":raw_sha,"binaries_sha256":bin_sha,"recipes_sha256":recipe_sha,"predictions_sha256":sha(out/"predictions.npz"),"config_sha256":cfg_sha,"input_sha256":c["input_sha256"],"seconds":time.monotonic()-started,"limitations":["Nested outer development data are reused.","Only quality is routed; all ten defect bits remain exact frozen Stack7 bits."]})

if __name__=="__main__": main()
