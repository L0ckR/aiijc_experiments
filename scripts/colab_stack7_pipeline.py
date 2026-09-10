"""Portable, resumable orchestration of the audited Stack7 nested/refit pipeline.

This module changes paths and recomputes input pins; model and metric work is
delegated to the original audited runners named in the asset manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("siglip_current", "dino_current", "stat_current", "convnext_base",
           "convnext_run_a", "convnext_geometry", "convnext_run_b")


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: str | Path):
    return json.loads(Path(path).read_text())


def write_new(path: str | Path, value) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2); stream.write("\n")


def replace_paths(value, replacements: dict[str, str]):
    """Recursively replace exact prefixes, longest first."""
    if isinstance(value, dict):
        return {replace_paths(k, replacements): replace_paths(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_paths(v, replacements) for v in value]
    if not isinstance(value, str):
        return value
    for old in sorted(replacements, key=len, reverse=True):
        if value == old or value.startswith(old + "/"):
            return replacements[old] + value[len(old):]
    return value


def repin(config: dict, *, allow_missing: set[str] = frozenset()) -> dict:
    """Rebuild a config input map from current bytes; missing inputs fail closed."""
    result = dict(config); pins = {}
    for path in config.get("input_sha256", {}):
        p = Path(path)
        if p.exists() and p.is_file():
            pins[path] = sha256(p)
        elif path not in allow_missing:
            raise FileNotFoundError(f"required pinned input missing: {path}")
    result["input_sha256"] = pins
    return result


def repin_declared(paths, *, omitted_prefixes=()) -> tuple[dict[str,str],list[str]]:
    pins,omitted={},[]
    for path in paths:
        if Path(path).is_file(): pins[path]=sha256(path)
        elif any(path==p or path.startswith(p+"/") for p in omitted_prefixes): omitted.append(path)
        else: omitted.append(path)
    return pins,omitted


def require_files(paths) -> None:
    missing=[str(p) for p in paths if not Path(p).is_file()]
    if missing: raise FileNotFoundError("required portable runtime inputs missing: "+", ".join(missing))


def quarantine_incomplete(path: Path, work: Path) -> Path:
    """Move an incomplete pipeline-owned artifact aside; never delete it."""
    resolved, owned = path.resolve(), work.resolve()
    if not resolved.is_relative_to(owned):
        raise ValueError(f"refusing to quarantine outside work root: {path}")
    qroot = work / "quarantine"
    qroot.mkdir(parents=True, exist_ok=True)
    target = qroot / f"{path.name}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    path.rename(target)
    return target


def quarantine_existing(paths, work: Path) -> list[str]:
    moved=[]
    for path in paths:
        path=Path(path)
        if path.exists(): moved.append(str(quarantine_incomplete(path,work)))
    return moved


def run_checked(command: list[str], log: Path, cwd: Path = ROOT) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        previous=log.with_name(log.name+".previous."+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        log.rename(previous)
    print("[stack7] start:"," ".join(command),"log:",log,flush=True)
    with log.open("x") as stream:
        process=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            stream.write(line);stream.flush();print(line,end="",flush=True)
        code=process.wait()
    if code: raise RuntimeError(f"exit {code}; inspect {log}")
    print("[stack7] completed:",log,flush=True)


def validate_prediction(path: Path, ids: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        actual = z["item_id"].astype(str).tolist()
        probability = np.asarray(z["probability"], dtype=np.float64)
    if actual != ids or probability.shape != (len(ids), 11) or not np.isfinite(probability).all():
        raise ValueError(f"invalid prediction contract: {path}")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError(f"probability outside [0,1]: {path}")
    return probability


def build_base_oof(nested_config: Path, destination: Path) -> None:
    """Assemble seven full outer-held OOF tensors from validated dev-fit outputs."""
    cfg, plan = read(nested_config), read(read(nested_config)["splits"])
    ids = plan["item_ids"]; loc = {v: i for i, v in enumerate(ids)}
    arrays = {s: np.full((len(ids), 11), np.nan, np.float32) for s in SOURCES}
    jobs = {}
    for entry in read(cfg["jobs"]):
        job = read(entry["path"]); jobs[(job["outer"], job["role"], job["inner"], job["source"])] = job
    for outer in plan["outer_splits"]:
        held = outer["held_ids"]; ix = [loc[x] for x in held]
        for source in SOURCES:
            job = jobs[(outer["outer"], "dev", None, source)]
            both = outer["cal_ids"] + held
            probability = validate_prediction(Path(job["output_dir"]) / "predictions.npz", both)
            arrays[source][ix] = probability[len(outer["cal_ids"]):].astype(np.float32)
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("base OOF coverage incomplete")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists(): raise FileExistsError(destination)
    np.savez_compressed(destination, item_id=np.asarray(ids), **arrays)


def nested_evaluation_complete(config_path: Path) -> bool:
    cfg=read(config_path); root=Path(cfg["report"]); rp=root/"evaluation/results.json";pp=root/"evaluation/predictions.npz"
    if not (rp.is_file() and pp.is_file()): return False
    result=read(rp)
    valid=(result.get("status")=="completed" and result.get("rows")==8964 and result.get("producers")==84
           and result.get("sources")==list(SOURCES) and result.get("config_sha256")==sha256(config_path))
    if not valid: return False
    expected=read(cfg["splits"])["item_ids"]
    try:
        with np.load(pp,allow_pickle=False) as z:
            return (z["item_id"].astype(str).tolist()==expected and z["labels"].shape==(8964,11)
                    and z["stack7_binary"].shape==(8964,11) and z["stack7_probability"].shape==(8964,11)
                    and np.isin(z["labels"],[0,1]).all() and np.isin(z["stack7_binary"],[0,1]).all())
    except (KeyError,ValueError,OSError): return False


def adapt_json(source: Path, destination: Path, replacements: dict[str, str], updates=None) -> dict:
    value = replace_paths(read(source), replacements)
    if updates: value.update(updates)
    value = repin(value)
    write_new(destination, value)
    return value


def context(config_path: Path):
    c = read(config_path); work = Path(c["work_root"]) / c.get("training_subdir","training"); assets = Path(c["assets_root"])
    manifest = read(assets / "manifest.json")
    if manifest.get("sources") != list(SOURCES): raise ValueError("asset source order mismatch")
    return c, work, assets, manifest


def configure(config_path: Path) -> None:
    c, work, assets, m = context(config_path)
    marker=work/"configured.json"
    if marker.exists():
        state=read(marker)
        if state.get("pipeline_config_sha256")!=sha256(config_path): raise ValueError("configured stage belongs to another pipeline config")
        if state.get("nested_config_sha256")!=sha256(work/"configs/nested.json"): raise ValueError("configured nested config changed")
        return
    if work.exists(): quarantine_incomplete(work,Path(c["work_root"]))
    work.mkdir(parents=True, exist_ok=False)
    nested, models = work / "nested", work / "models/nested"
    nested.mkdir(parents=True); models.mkdir(parents=True)
    py = c.get("python", sys.executable)
    run_checked([py, "scripts/prepare_nested_seven_splits.py", "--report", str(nested), "--models", str(models),
                 "--labels", c["train_labels"], "--folds", str(assets / m["folds"]), "--seed", str(c.get("split_seed", 20260908))],
                work / "logs/prepare.log")
    historical = read(assets / m["nested_config"])
    replacements = {historical["report"]: str(nested), historical["model_root"]: str(models),
                    historical["data_root"]: c["data_root"], historical["labels"]: c["train_labels"],
                    historical["folds"]: str(assets / m["folds"]),
                    historical["gpu_recipe_file"]: str(work / "configs/nested_gpu_recipes.json"),
                    historical["cpu_recipe_file"]: str(work / "configs/nested_cpu_recipes.json")}
    replacements.update(c.get("path_replacements", {}))
    original_gpu=read(assets/m["nested_gpu_recipes"])
    for source,weight in c["pretrained_weights"].items(): replacements[original_gpu["recipes"][source]["pretrained_path"]]=weight
    for source,cache in c.get("descriptor_caches",{}).items():
        old=original_gpu["recipes"][source].get("cache")
        if old: replacements[old]=cache
    original_cpu=read(assets/m["nested_cpu_recipes"])
    replacements[original_cpu["sources"]["convnext_geometry"]["fixed_schema_source"]]=str(assets/m["geometry87_schema"])
    gpu = replace_paths(original_gpu, replacements)
    for source, weight in c["pretrained_weights"].items(): gpu["recipes"][source]["pretrained_path"] = weight
    for source, cache in c.get("descriptor_caches", {}).items(): gpu["recipes"][source]["cache"] = cache
    gpu["source_hashes"] = {p: sha256(p) for p in gpu["source_hashes"]}
    write_new(work / "configs/nested_gpu_recipes.json", gpu)
    cpu = replace_paths(read(assets / m["nested_cpu_recipes"]), replacements); cpu["data_root"] = c["data_root"]
    cpu["sources"]["convnext_geometry"]["fixed_schema_source"] = str(assets/m["geometry87_schema"])
    write_new(work / "configs/nested_cpu_recipes.json", cpu)
    cache_inputs=[]
    for cache in c.get("descriptor_caches",{}).values():
        cache_inputs += [Path(cache)/n for n in ("train.npy","train_ids.csv","config.json","train_complete.json")]
    require_files([historical["gpu_runner"],historical["cpu_runner"],"src/nested_seven_contract.py","src/config.py",
                   c["train_labels"],assets/m["folds"],assets/m["geometry87_schema"],*c["pretrained_weights"].values(),*cache_inputs])
    historical = replace_paths(historical, replacements)
    historical.update(report=str(nested), model_root=str(models), data_root=c["data_root"], labels=c["train_labels"],
                      folds=str(assets/m["folds"]), splits=str(nested/"splits.json"), jobs=str(nested/"jobs.json"),
                      gpu_recipe_file=str(work/"configs/nested_gpu_recipes.json"), cpu_recipe_file=str(work/"configs/nested_cpu_recipes.json"))
    historical["gpu_recipes_sha256"] = sha256(work/"configs/nested_gpu_recipes.json")
    # The old map is a declaration, not permission to reuse old outputs.
    historical["input_sha256"],historical["portable_omitted_historical_pins"] = repin_declared(
        historical.get("input_sha256",{}),omitted_prefixes=(str(nested),))
    for p in [historical["gpu_runner"], historical["cpu_runner"], "src/nested_seven_contract.py", historical["labels"],
              historical["folds"],historical["splits"],historical["jobs"],historical["gpu_recipe_file"],historical["cpu_recipe_file"]]:
        historical["input_sha256"][p]=sha256(p)
    write_new(work / "configs/nested.json", historical)
    write_new(work / "configured.json", {"status":"configured", "pipeline_config_sha256":sha256(config_path),
              "nested_config_sha256":sha256(work/"configs/nested.json")})


def validate(config_path: Path, lane: str, limit: int | None = None) -> None:
    c, work, _, _ = context(config_path); cfg = work / "configs/nested.json"; py=c.get("python",sys.executable)
    if lane in ("cpu","gpu"):
        master=read(cfg)
        for entry in read(master["jobs"]):
            if entry["lane"]!=lane: continue
            job=read(entry["path"]);out,checkpoint=Path(job["output_dir"]),Path(job["checkpoint_dir"])
            # Let the original queue validate completed reports. Only quarantine visibly partial attempts.
            if out.exists() and not (out/"fit_report.json").exists(): quarantine_incomplete(out,work)
            if checkpoint.exists() and not out.exists(): quarantine_incomplete(checkpoint,work)
        command=[py,"-u","scripts/run_nested_seven_queue_r02.py","--config",str(cfg),"--lane",lane]
        if limit is not None: command += ["--limit",str(limit)]
        run_checked(command, work/f"logs/nested_{lane}.log")
    elif lane == "evaluate":
        if nested_evaluation_complete(cfg): return
        if (work/"nested/evaluation").exists(): quarantine_incomplete(work/"nested/evaluation",work)
        if (Path(read(cfg)["model_root"])/"meta").exists(): quarantine_incomplete(Path(read(cfg)["model_root"])/"meta",work)
        run_checked([py,"-u","scripts/evaluate_nested_seven_stack_r02.py","--config",str(cfg)], work/"logs/nested_evaluate.log")
        if not nested_evaluation_complete(cfg): raise ValueError("nested evaluator did not produce a validated completion")
    else: raise ValueError(lane)


def prepare_refit(config_path: Path) -> None:
    c, work, assets, m = context(config_path); refit=work/"refit"
    if not nested_evaluation_complete(work/"configs/nested.json"):
        raise ValueError("validated nested evaluation required before refit")
    marker=refit/"refit_prepared.json"
    if marker.exists():
        state=read(marker)
        if state.get("nested_results_sha256")!=sha256(work/"nested/evaluation/results.json"): raise ValueError("nested result changed")
        if state.get("base_oof_sha256")!=sha256(refit/"meta_input/base7_oof.npz"): raise ValueError("base OOF changed")
        if state.get("pipeline_source_sha256")!=sha256(__file__): raise ValueError("prepared refit belongs to another orchestrator source")
        for p,h in state.get("prepared_config_sha256",{}).items():
            if sha256(p)!=h: raise ValueError("prepared refit config changed: "+p)
        return
    quarantine_existing([refit,work/"models/refit",work/"configs/refit_common.json",work/"configs/refit_cpu.json",
                         work/"configs/refit_gpu.json",work/"configs/full_cpu_recipes.json",work/"configs/full_gpu_recipes.json"],work)
    refit.mkdir()
    build_base_oof(work/"configs/nested.json", refit/"meta_input/base7_oof.npz")
    # Full configs/jobs are path-adapted historical protocols; all existing inputs are freshly pinned.
    base_common=read(assets/m["full_common_config"])
    repl={base_common["report"]:str(refit),base_common["model_root"]:str(work/"models/refit"),base_common["data_root"]:c["data_root"],
          base_common["labels"]:c["train_labels"],base_common["test_ids"]:c["test_ids"]}; repl.update(c.get("path_replacements",{}))
    original_full_gpu_recipes=read(assets/m["full_gpu_recipes"])
    for source, weight in c["pretrained_weights"].items():
        repl[original_full_gpu_recipes["recipes"][source]["pretrained_path"]]=weight
    for source, cache in c.get("descriptor_caches",{}).items():
        old=original_full_gpu_recipes["recipes"][source].get("cache")
        if old: repl[old]=cache
    original_cpu_cfg=read(assets/m["full_cpu_config"]);original_gpu_cfg=read(assets/m["full_gpu_config"])
    repl[original_cpu_cfg["cpu_recipe_file"]]=str(work/"configs/full_cpu_recipes.json")
    repl[original_gpu_cfg["gpu_recipe_file"]]=str(work/"configs/full_gpu_recipes.json")
    repl[original_gpu_cfg["validated_gpu_recipe_file"]]=str(work/"configs/nested_gpu_recipes.json")
    (refit/"jobs").mkdir(); (work/"models/refit").mkdir(parents=True)
    for source in SOURCES:
        src=assets/m["full_jobs"][source]; job=replace_paths(read(src),repl)
        job["output_dir"]=str(refit/"fits"/f"full_{source}");job["checkpoint_dir"]=str(work/"models/refit"/f"full_{source}")
        write_new(refit/"jobs"/f"full_{source}.json",job)
    common=replace_paths(base_common,repl); common["report"]=str(refit);common["model_root"]=str(work/"models/refit");common["data_root"]=c["data_root"]
    common["labels"],common["test_ids"]=c["train_labels"],c["test_ids"]
    common["nested_run"]=str(work/"nested"); common["nested_results_sha256"]=sha256(work/"nested/evaluation/results.json")
    common["input_sha256"]={p:sha256(p) for p in common.get("input_sha256",{}) if Path(p).exists()}
    write_new(work/"configs/refit_common.json",common)
    # Adapt the exact historical CPU/GPU recipes and runtime configs.
    for kind in ("cpu", "gpu"):
        recipes_path = work/f"configs/full_{kind}_recipes.json"
        recipes = replace_paths(read(assets/m[f"full_{kind}_recipes"]), repl)
        if kind == "cpu":
            recipes["data_root"] = c["data_root"]
            if "sources" in recipes and "convnext_geometry" in recipes["sources"]:
                recipes["sources"]["convnext_geometry"]["fixed_schema_source"] = str(assets/m["geometry87_schema"])
        else:
            for source, weight in c["pretrained_weights"].items(): recipes["recipes"][source]["pretrained_path"] = weight
            for source, cache in c.get("descriptor_caches",{}).items(): recipes["recipes"][source]["cache"] = cache
            recipes["source_hashes"]={p:sha256(p) for p in recipes.get("source_hashes",{})}
        write_new(recipes_path, recipes)
        runtime = replace_paths(read(assets/m[f"full_{kind}_config"]), repl)
        runtime.update(report=str(refit), model_root=str(work/"models/refit"), data_root=c["data_root"],
                       labels=c["train_labels"], test_ids=c["test_ids"], **{f"{kind}_recipe_file":str(recipes_path)})
        if kind == "gpu":
            runtime["gpu_recipes_sha256"] = sha256(recipes_path)
            runtime["validated_gpu_recipe_file"] = str(work/"configs/nested_gpu_recipes.json")
            runtime["validated_gpu_recipe_sha256"] = sha256(work/"configs/nested_gpu_recipes.json")
            runtime["gpu_jobs"]=[{"id":f"full_{s}","source":s,"path":str(refit/"jobs"/f"full_{s}.json"),
                                  "sha256":sha256(refit/"jobs"/f"full_{s}.json")} for s in SOURCES if s not in ("stat_current","convnext_geometry")]
        runtime["input_sha256"],runtime["portable_omitted_historical_pins"] = repin_declared(
            runtime.get("input_sha256",{}),omitted_prefixes=(str(refit),str(work/"models/refit")))
        runtime["input_sha256"][str(recipes_path)] = sha256(recipes_path)
        for path in c["pretrained_weights"].values(): runtime["input_sha256"][path]=sha256(path)
        write_new(work/f"configs/refit_{kind}.json", runtime)
    # Meta config is created now but cannot execute before nested OOF exists (already checked above).
    meta=replace_paths(read(assets/m["meta_config"]),repl);meta.update(labels=c["train_labels"],folds=str(assets/m["folds"]),output_dir=str(refit/"meta_fit"))
    meta["oof_package"]["path"]=str(refit/"meta_input/base7_oof.npz")
    meta["input_sha256"]={p:sha256(p) for p in [meta["labels"],meta["folds"],meta["oof_package"]["path"],"scripts/build_refit_seven_meta.py","src/block_calibration_v2.py","src/nested_seven_contract.py"]}
    write_new(refit/"meta_config.json",meta)
    prepared=[work/"configs/refit_common.json",work/"configs/refit_cpu.json",work/"configs/refit_gpu.json",
              work/"configs/full_cpu_recipes.json",work/"configs/full_gpu_recipes.json",refit/"meta_config.json"]
    write_new(marker,{"status":"prepared","nested_results_sha256":sha256(work/"nested/evaluation/results.json"),
              "base_oof_sha256":sha256(refit/"meta_input/base7_oof.npz"),"pipeline_source_sha256":sha256(__file__),
              "prepared_config_sha256":{str(p):sha256(p) for p in prepared}})


def completed_full(job: dict, refit: Path) -> bool:
    reportp=Path(job["output_dir"])/"fit_report.json"; predp=Path(job["output_dir"])/"predictions.npz"
    replayp=refit/"independent_audits"/job["id"]/"replay.json"
    if not (reportp.exists() and predp.exists() and replayp.exists()): return False
    report,replay=read(reportp),read(replayp)
    expected=report.get("predictions_sha256",report.get("prediction_sha256"))
    checkpoints=report.get("checkpoints") or [{"path":report.get("checkpoint"),"sha256":report.get("checkpoint_sha256")}]
    if any(not row.get("path") or sha256(row["path"])!=row.get("sha256",row.get("model_state_sha256")) for row in checkpoints): return False
    replay_prediction=replay.get("predictions_sha256",replay.get("prediction_sha256"))
    replay_delta=replay.get("raw_max_abs",replay.get("max_abs_delta",float("inf")))
    replay_ok=(replay.get("status") in ("PASS","passed","completed") and replay.get("passed",True) is True)
    return (report.get("status")=="completed" and report.get("job_id")==job["id"] and expected==sha256(predp)
            and replay_ok and replay_prediction==expected and replay_delta <= 1e-6
            and replay.get("fit_report_sha256")==sha256(reportp))


def refit(config_path: Path, lane: str, selected_source: str | None = None) -> None:
    c,work,_,_=context(config_path);refit_root=work/"refit";py=c.get("python",sys.executable)
    wanted=("stat_current","convnext_geometry") if lane=="cpu" else tuple(s for s in SOURCES if s not in ("stat_current","convnext_geometry"))
    if selected_source is not None:
        if selected_source not in wanted: raise ValueError("source is not on selected lane")
        wanted=(selected_source,)
    cfg=work/f"configs/refit_{lane}.json"
    for source in wanted:
        jobp=refit_root/"jobs"/f"full_{source}.json";job=read(jobp)
        if completed_full(job,refit_root): continue
        # A partial attempt is never silently reused. Preserve it before retry.
        for p in (Path(job["output_dir"]),Path(job["checkpoint_dir"]),refit_root/"independent_audits"/job["id"]):
            if p.exists(): quarantine_incomplete(p,work)
        producer="scripts/refit_seven_cpu_producer.py" if lane=="cpu" else "scripts/refit_seven_gpu_producer.py"
        replay="scripts/replay_refit_seven_cpu.py" if lane=="cpu" else "scripts/replay_refit_seven_gpu.py"
        run_checked([py,"-u",producer,"--config",str(cfg),"--job",str(jobp)],work/f"logs/{job['id']}.train.log")
        replay_root=refit_root/"independent_audits"/job["id"]
        replay_output=replay_root if lane=="gpu" else replay_root/"replay.json"
        cmd=[py,"-u",replay,"--config",str(cfg),"--job",str(jobp),"--output",str(replay_output)]
        if lane=="gpu": cmd += ["--limit","669","--atol","0.000001"]
        run_checked(cmd,work/f"logs/{job['id']}.replay.log")
        if not completed_full(job,refit_root): raise ValueError("saved-model replay did not validate: "+source)


def finalize(config_path: Path) -> None:
    c,work,assets,m=context(config_path);refit=work/"refit";py=c.get("python",sys.executable)
    complete=refit/"pipeline_complete.json"
    if complete.exists():
        state=read(complete)
        if state.get("submission_sha256")!=sha256(refit/"submission.csv"): raise ValueError("completed submission changed")
        if state.get("nested_results_sha256")!=sha256(work/"nested/evaluation/results.json"): raise ValueError("completed nested result changed")
        if state.get("submission_audit_sha256")!=sha256(refit/"SUBMISSION_AUDIT.json"): raise ValueError("completed audit changed")
        return
    if not all(completed_full(read(refit/"jobs"/f"full_{s}.json"),refit) for s in SOURCES):
        raise ValueError("all seven trained/replayed full refits required")
    meta=refit/"meta_fit/results.json"
    if (refit/"meta_fit").exists() and not meta.exists(): quarantine_incomplete(refit/"meta_fit",work)
    if meta.exists():
        mr=read(meta)
        if mr.get("status")!="completed" or mr.get("config_sha256")!=sha256(refit/"meta_config.json") or mr.get("meta_sha256")!=sha256(refit/"meta_fit/meta.joblib"):
            raise ValueError("existing meta completion changed or invalid")
    else: run_checked([py,"scripts/build_refit_seven_meta.py","--config",str(refit/"meta_config.json")],work/"logs/meta.log")
    package,package_manifest=refit/"test_source_package.npz",refit/"test_source_manifest.json"
    if package.exists() or package_manifest.exists():
        if not(package.exists() and package_manifest.exists()):
            quarantine_existing([package,package_manifest],work)
            run_checked([py,"scripts/package_seven_full_refit.py","--config",str(work/"configs/refit_common.json")],work/"logs/package.log")
        elif not(read(package_manifest).get("status")=="PASS"
               and read(package_manifest).get("package_sha256")==sha256(package)
               and read(package_manifest).get("config_sha256")==sha256(work/"configs/refit_common.json")):
            raise ValueError("partial or invalid existing test package")
    else: run_checked([py,"scripts/package_seven_full_refit.py","--config",str(work/"configs/refit_common.json")],work/"logs/package.log")
    source=read(assets/m["full_export_config"]); source.update(
        meta=str(refit/"meta_fit/meta.joblib"),template=str(assets/m["submission_template"]),
        test_package={"path":str(refit/"test_source_package.npz"),"ids_key":"item_id","source_keys":list(SOURCES)},
        output=str(refit/"submission.csv"),raw_output=str(refit/"submission_predictions.npz"),export_metadata=str(refit/"export_metadata.json"))
    source["input_sha256"]={p:sha256(p) for p in [source["meta"],source["test_package"]["path"],source["template"],
        "scripts/export_refit_seven_stack.py","scripts/build_refit_seven_meta.py","src/block_calibration_v2.py","src/config.py"]}
    export_cfg=refit/"export_config.json"
    if export_cfg.exists():
        if read(export_cfg)!=source: raise ValueError("existing export config differs")
    else: write_new(export_cfg,source)
    submission,raw,metadata=refit/"submission.csv",refit/"submission_predictions.npz",refit/"export_metadata.json"
    if submission.exists() or raw.exists() or metadata.exists():
        if not(submission.exists() and raw.exists() and metadata.exists()):
            quarantine_existing([submission,raw,metadata],work)
            run_checked([py,"scripts/export_refit_seven_stack.py","--config",str(export_cfg)],work/"logs/export.log")
        elif not(read(metadata).get("submission_sha256")==sha256(submission) and read(metadata).get("raw_sha256")==sha256(raw)):
            raise ValueError("invalid existing complete export")
    else: run_checked([py,"scripts/export_refit_seven_stack.py","--config",str(export_cfg)],work/"logs/export.log")
    run_checked([py,"scripts/validate_submission.py",str(refit/"submission.csv"),"--data",c["data_root"],"--test-ids",c["test_ids"]],work/"logs/validate_submission.log")
    audit=refit/"SUBMISSION_AUDIT.json"
    if not audit.exists():
        run_checked([py,"scripts/audit_seven_full_refit_submission.py","--config",str(work/"configs/refit_common.json"),"--meta",str(refit/"meta_fit/meta.joblib"),
                     "--predictions",str(raw),"--submission",str(submission),"--output",str(audit)],work/"logs/audit_submission.log")
    ar=read(audit)
    if ar.get("status")!="PASS" or ar.get("rows")!=669 or ar.get("submission_sha256")!=sha256(submission): raise ValueError("submission audit failed")
    write_new(refit/"pipeline_complete.json",{"status":"completed","submission":str(refit/"submission.csv"),
              "submission_sha256":sha256(refit/"submission.csv"),"nested_results_sha256":sha256(work/"nested/evaluation/results.json"),
              "submission_audit_sha256":sha256(audit)})


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--limit",type=int);ap.add_argument("--source",choices=SOURCES)
    ap.add_argument("stage",choices=("configure","nested-cpu","nested-gpu","nested-evaluate","prepare-refit","refit-cpu","refit-gpu","export"))
    a=ap.parse_args()
    if a.stage=="configure": configure(a.config)
    elif a.stage=="prepare-refit": prepare_refit(a.config)
    elif a.stage in ("refit-cpu","refit-gpu"): refit(a.config,a.stage.removeprefix("refit-"),a.source)
    elif a.stage=="export": finalize(a.config)
    else: validate(a.config,a.stage.removeprefix("nested-"),a.limit)


if __name__ == "__main__": main()
