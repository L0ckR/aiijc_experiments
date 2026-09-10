"""Visible, self-contained orchestration for the native Stack7 notebook.

This file is copied into ordinary notebook cells.  It deliberately imports no
project module and never launches another Python process.  The notebook must
define TRAIN_LABELS, SOURCES, TARGET_COLUMNS, OUTPUT_DIR and train_source.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _ids_hash(ids):
    return _sha_bytes("\n".join(map(str, ids)).encode("utf-8"))


def _json_hash(value):
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode("utf-8"))


def _array_hash(value):
    a = np.ascontiguousarray(value)
    return _json_hash({"dtype": a.dtype.str, "shape": list(a.shape),
                       "bytes_sha256": _sha_bytes(a.tobytes())})


def _context():
    required = ("TRAIN_LABELS", "SOURCES", "TARGET_COLUMNS", "OUTPUT_DIR", "train_source")
    missing = [name for name in required if name not in globals()]
    if missing:
        raise RuntimeError("Notebook must define: " + ", ".join(missing))
    labels = TRAIN_LABELS
    if not isinstance(labels, pd.DataFrame) or not labels.index.is_unique:
        raise ValueError("TRAIN_LABELS must be a DataFrame with unique item_id index")
    targets = list(TARGET_COLUMNS)
    sources = list(SOURCES)
    if len(targets) != 11 or len(sources) != 7 or len(set(targets)) != 11 or len(set(sources)) != 7:
        raise ValueError("Stack7 requires exactly 11 ordered targets and seven ordered sources")
    if not set(targets).issubset(labels.columns):
        raise ValueError("TRAIN_LABELS lacks target columns")
    y = labels[targets].to_numpy()
    if y.shape != (len(labels), 11) or not np.isin(y, (0, 1)).all():
        raise ValueError("training labels must be binary N x 11")
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    return labels, labels.index.astype(str).to_numpy(), y.astype(np.int8), sources, targets, out


def get_nested_plan(outer_seed=42, nested_seed=20260908, expected_fold_ids_sha256=None):
    """Recreate the historical 3 outer and 3 inner folds from raw labels.

    TRAIN_LABELS must retain raw train.csv row order: that was the row order fed
    to the original outer MultilabelStratifiedKFold.  Within each outer split,
    IDs are sorted exactly as in the historical nested-plan builder.
    """
    labels, raw_ids, raw_y, sources, targets, _ = _context()
    splitter = MultilabelStratifiedKFold(3, shuffle=True, random_state=outer_seed)
    raw_fold = np.full(len(raw_ids), -1, dtype=np.int8)
    for fold, (_, val) in enumerate(splitter.split(np.zeros(len(raw_ids)), raw_y)):
        raw_fold[val] = fold
    fold_by_id = dict(zip(raw_ids.tolist(), raw_fold.tolist()))
    ids = np.asarray(sorted(raw_ids.tolist()), dtype=str)
    y = labels.loc[ids, targets].to_numpy(np.int8)
    folds = np.asarray([fold_by_id[x] for x in ids], dtype=np.int8)
    fold_contract = _json_hash({"item_ids": ids.tolist(), "outer_fold": folds.tolist()})
    if expected_fold_ids_sha256 is not None and fold_contract != expected_fold_ids_sha256:
        raise ValueError("derived historical outer-fold mapping does not match expected hash")
    outers = []
    for outer in range(3):
        train = np.flatnonzero(folds != outer)
        held = np.flatnonzero(folds == outer)
        parts = list(MultilabelStratifiedKFold(3, shuffle=True,
                     random_state=nested_seed + outer).split(train, y[train]))
        dev, cal = train[parts[0][0]], train[parts[0][1]]
        inner_parts = list(MultilabelStratifiedKFold(3, shuffle=True,
                           random_state=nested_seed + outer).split(dev, y[dev]))
        inner = [{"inner": k, "fit_ids": ids[dev[fit]].tolist(),
                  "val_ids": ids[dev[val]].tolist()} for k, (fit, val) in enumerate(inner_parts)]
        outers.append({"outer": outer, "dev_ids": ids[dev].tolist(),
                       "cal_ids": ids[cal].tolist(), "held_ids": ids[held].tolist(),
                       "inner_splits": inner})
    plan = {"schema": "stack7_native_nested_plan_v1", "item_ids": ids.tolist(),
            "sources": sources, "targets": targets, "outer_seed": outer_seed,
            "nested_seed": nested_seed, "fold_contract_sha256": fold_contract,
            "outer_splits": outers}
    plan["plan_sha256"] = _json_hash(plan)
    return plan


def _validate_probability(value, ids):
    p = np.asarray(value)
    if p.shape != (len(ids), 11) or p.dtype.kind not in "fc" or not np.isfinite(p).all():
        raise ValueError("train_source must return finite N x 11 probabilities")
    p = p.astype(np.float64, copy=False)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("source probabilities must lie in [0,1]")
    return p


def run_source_job(source, fit_ids, predict_ids, seed, phase, run_key,
                   recipe_hash):
    """Run or safely resume one source fit using a plain NPZ + JSON contract."""
    _, _, _, sources, _, out = _context()
    if source not in sources or len(set(fit_ids) & set(predict_ids)):
        raise ValueError("invalid source or overlapping fit/predict IDs")
    spec = {"source": source, "fit_ids_sha256": _ids_hash(fit_ids),
            "predict_ids_sha256": _ids_hash(predict_ids), "seed": int(seed),
            "phase": str(phase), "run_key": str(run_key), "recipe_hash": str(recipe_hash)}
    job_dir = out / "source_jobs" / run_key
    manifest_path, array_path = job_dir / "manifest.json", job_dir / "predictions.npz"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("spec") != spec:
            raise ValueError("cached source job has a different logical contract: " + run_key)
        if manifest.get("status") == "completed":
            if not array_path.is_file():
                raise ValueError("completed source job lacks predictions: " + run_key)
            try:
                with np.load(array_path, allow_pickle=False) as z:
                    saved_ids, p = z["item_id"].astype(str).tolist(), z["probability"]
            except Exception as error:
                raise ValueError("completed source job archive is unreadable: " + run_key) from error
            if saved_ids != list(predict_ids) or _array_hash(p) != manifest.get("probability_sha256"):
                raise ValueError("completed source job is stale or corrupt: " + run_key)
            return _validate_probability(p, predict_ids)
        if manifest.get("status") != "running":
            raise ValueError("source job manifest has an unsupported status: " + run_key)
        interrupted_root = out / "interrupted_jobs"
        interrupted_root.mkdir(exist_ok=True)
        job_dir.rename(interrupted_root / f"{run_key}_{uuid.uuid4().hex}")
    if job_dir.exists():
        if any(job_dir.iterdir()):
            raise FileExistsError("nonempty source job without a manifest is not safe to resume: " + str(job_dir))
        interrupted_root = out / "interrupted_jobs"
        interrupted_root.mkdir(exist_ok=True)
        job_dir.rename(interrupted_root / f"{run_key}_{uuid.uuid4().hex}")
    job_dir.mkdir(parents=True)
    running = {"schema": "stack7_native_source_job_v1", "status": "running", "spec": spec}
    manifest_path.write_text(json.dumps(running, indent=2) + "\n")
    p = _validate_probability(train_source(source, list(fit_ids), list(predict_ids),
                                            int(seed), str(phase), str(run_key)), predict_ids)
    np.savez_compressed(array_path, item_id=np.asarray(predict_ids, dtype=str), probability=p)
    manifest = {"schema": "stack7_native_source_job_v1", "status": "completed", "spec": spec,
                "probability_sha256": _array_hash(p), "rows": len(predict_ids)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return p


def run_nested_sources(plan, recipe_hash, sources=None, jobs=None):
    """Execute/resume the historical 84 source fits and return their arrays."""
    if plan.get("plan_sha256") != _json_hash({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("nested plan changed")
    selected = list(plan["sources"] if sources is None else sources)
    if len(set(selected)) != len(selected) or not set(selected).issubset(plan["sources"]):
        raise ValueError("sources must be a unique subset of the seven planned sources")
    results = {} if jobs is None else dict(jobs)
    for outer in plan["outer_splits"]:
        number = outer["outer"]
        roles = [("inner", x["inner"], x["fit_ids"], x["val_ids"])
                 for x in outer["inner_splits"]]
        roles.append(("dev", None, outer["dev_ids"], outer["cal_ids"] + outer["held_ids"]))
        for role, inner, fit_ids, predict_ids in roles:
            for source in selected:
                si = plan["sources"].index(source)
                seed = 42 + number * 1000 + (inner if inner is not None else 3) * 100 + si
                key = f"o{number}_{'i'+str(inner) if role == 'inner' else 'dev'}_{source}"
                results[(number, role, inner, source)] = run_source_job(
                    source, fit_ids, predict_ids, seed, "nested_" + role, key, recipe_hash)
    expected_keys = {(o["outer"], role, inner, source)
                     for o in plan["outer_splits"]
                     for role, inner in [("inner", x["inner"]) for x in o["inner_splits"]] + [("dev", None)]
                     for source in plan["sources"]}
    if not set(results).issubset(expected_keys):
        raise ValueError("jobs contains identities outside the nested plan")
    return results


def _logits(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def fit_same_label_meta(parts, labels, seed=42):
    parts, labels = np.asarray(parts, np.float64), np.asarray(labels, np.int8)
    if parts.shape != (len(labels), 11, 7) or labels.shape[1:] != (11,):
        raise ValueError("meta inputs must be N x 11 x 7 and labels N x 11")
    state = []
    for j in range(11):
        if np.unique(labels[:, j]).size == 1:
            state.append({"constant": float(labels[0, j])})
        else:
            model = LogisticRegression(C=.1, max_iter=2000, solver="lbfgs",
                                       class_weight=None, random_state=int(seed))
            model.fit(_logits(parts[:, j, :]), labels[:, j])
            state.append({"coef": model.coef_[0].astype(float).tolist(),
                          "intercept": float(model.intercept_[0])})
    return {"schema": "stack7_same_label_meta_v1", "seed": int(seed), "labels": state}


def predict_same_label_meta(state, parts):
    parts = np.asarray(parts, dtype=np.float64)
    if parts.ndim != 3 or parts.shape[1:] != (11, 7):
        raise ValueError("meta inputs must be N x 11 x 7")
    out = np.empty((len(parts), 11), dtype=np.float64)
    for j, entry in enumerate(state["labels"]):
        if "constant" in entry:
            out[:, j] = entry["constant"]
        else:
            z = _logits(parts[:, j, :]) @ np.asarray(entry["coef"], np.float64) + entry["intercept"]
            out[:, j] = np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))
    return out


def _separating_threshold(included, excluded):
    if excluded is None:
        return float(included)
    midpoint = float(excluded) + (float(included) - float(excluded)) / 2.0
    return midpoint if float(excluded) < midpoint <= float(included) else float(included)


def optimize_f1_thresholds(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities, np.float64)
    if labels.shape != probabilities.shape or labels.ndim != 2 or not len(labels):
        raise ValueError("labels and probabilities need matching non-empty 2-D shapes")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(probabilities).all():
        raise ValueError("invalid threshold inputs")
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    for j in range(labels.shape[1]):
        truth, score = labels[:, j].astype(np.int64), probabilities[:, j]
        if truth.sum() == 0:
            thresholds[j] = np.nextafter(score.max(), np.inf); continue
        order = np.argsort(-score, kind="stable")
        t, s = truth[order], score[order]
        tp, fp, positives = np.cumsum(t), np.cumsum(1 - t), int(t.sum())
        f1 = 2.0 * tp / np.maximum(2 * tp + fp + positives - tp, 1)
        ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
        best = int(ends[np.argmax(f1[ends])])
        thresholds[j] = _separating_threshold(s[best], s[best + 1] if best + 1 < len(s) else None)
    return thresholds


def _quality_probability(probability, alpha, rule):
    p = np.asarray(probability, np.float64)
    no_defect = np.prod(1 - p[:, :10], axis=1) if rule == "product" else 1 - p[:, :10].max(axis=1)
    return float(alpha) * p[:, 10] + (1 - float(alpha)) * no_defect


def _binary_f1(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn = np.count_nonzero(y & p), np.count_nonzero(~y & p), np.count_nonzero(y & ~p)
    return 0.0 if 2 * tp + fp + fn == 0 else 2.0 * tp / (2 * tp + fp + fn)


def fit_block_calibration(labels, quality_probability, defect_probability, targets=None):
    y, q, d = np.asarray(labels, np.int8), np.asarray(quality_probability, np.float64), np.asarray(defect_probability, np.float64)
    if y.shape != q.shape or d.shape != (len(y), 10) or y.shape[1] != 11:
        raise ValueError("calibration shapes differ")
    dt = optimize_f1_thresholds(y[:, :10], d)
    best = None
    for rule in ("product", "max"):
        for alpha in np.linspace(0, 1, 21):
            qp = _quality_probability(q, alpha, rule)
            threshold = optimize_f1_thresholds(y[:, 10:], qp[:, None])[0]
            candidate = (_binary_f1(y[:, 10], qp >= threshold), float(alpha), rule, float(threshold))
            if best is None or candidate[0] > best[0]: best = candidate
    return {"schema": "ai_challenge.block_calibration", "version": 2,
            "target_columns": list(TARGET_COLUMNS if targets is None else targets),
            "quality": {"alpha": best[1], "rule": best[2], "threshold": best[3]},
            "defects": {"thresholds": dt.tolist()}}


def apply_block_calibration(quality_probability, defect_probability, recipe):
    q, d = np.asarray(quality_probability, np.float64), np.asarray(defect_probability, np.float64)
    qr = recipe["quality"]
    qp = _quality_probability(q, qr["alpha"], qr["rule"])
    return np.column_stack([d >= np.asarray(recipe["defects"]["thresholds"]),
                            qp >= qr["threshold"]]).astype(np.int8)


def competition_metrics(y, prediction, raw=None):
    y, prediction = np.asarray(y, np.int8), np.asarray(prediction, np.int8)
    counts, f1 = [], []
    for j in range(11):
        a, b = y[:, j].astype(bool), prediction[:, j].astype(bool)
        tp, fp, fn = int(np.count_nonzero(a & b)), int(np.count_nonzero(~a & b)), int(np.count_nonzero(a & ~b))
        counts.append({"tp": tp, "fp": fp, "fn": fn}); f1.append(_binary_f1(a, b))
    support = y[:, :10].sum(axis=0)
    artefacts = float(np.average(f1[:10], weights=support)) if support.sum() else 0.0
    result = {"quality_f1": float(f1[10]), "artefacts_f1": artefacts,
              "score": 10.0 * (float(f1[10]) + artefacts), "counts": counts}
    if raw is not None:
        result["average_precision"] = [float(average_precision_score(y[:, j], raw[:, j])) for j in range(11)]
    return result


def evaluate_nested_stack7(plan, jobs):
    """Fit meta on inner OOF, calibrate on cal only, and score each held fold."""
    labels, _, _, sources, targets, out = _context()
    ids = np.asarray(plan["item_ids"], dtype=str)
    y = labels.loc[ids, targets].to_numpy(np.int8)
    expected_jobs = {(o["outer"], role, inner, source)
                     for o in plan["outer_splits"]
                     for role, inner in [("inner", x["inner"]) for x in o["inner_splits"]] + [("dev", None)]
                     for source in sources}
    if set(jobs) != expected_jobs:
        raise ValueError("all and only the 84 nested source jobs are required")
    location = {x: i for i, x in enumerate(ids)}
    pooled_raw = np.full((len(ids), 11), np.nan)
    pooled_binary = np.full((len(ids), 11), -1, np.int8)
    source_oof = np.full((len(ids), 11, 7), np.nan)
    records, saved = [], {}
    for outer in plan["outer_splits"]:
        n, dev, cal, held = outer["outer"], outer["dev_ids"], outer["cal_ids"], outer["held_ids"]
        devloc = {x: i for i, x in enumerate(dev)}
        inner_oof = np.full((len(dev), 11, 7), np.nan)
        cal_parts, held_parts = np.empty((len(cal), 11, 7)), np.empty((len(held), 11, 7))
        for si, source in enumerate(sources):
            for inner in outer["inner_splits"]:
                p = jobs[(n, "inner", inner["inner"], source)]
                inner_oof[[devloc[x] for x in inner["val_ids"]], :, si] = p
            p = jobs[(n, "dev", None, source)]
            cal_parts[:, :, si], held_parts[:, :, si] = p[:len(cal)], p[len(cal):]
        if not np.isfinite(inner_oof).all(): raise ValueError("incomplete inner OOF")
        state = fit_same_label_meta(inner_oof, labels.loc[dev, targets].to_numpy(np.int8), 42 + n)
        cal_raw, held_raw = predict_same_label_meta(state, cal_parts), predict_same_label_meta(state, held_parts)
        recipe = fit_block_calibration(labels.loc[cal, targets].to_numpy(np.int8), cal_raw, cal_raw[:, :10], targets)
        held_binary = apply_block_calibration(held_raw, held_raw[:, :10], recipe)
        ix = [location[x] for x in held]
        pooled_raw[ix], pooled_binary[ix], source_oof[ix] = held_raw, held_binary, held_parts
        records.append({"outer": n, "recipe": recipe,
                        "metrics": competition_metrics(labels.loc[held, targets].to_numpy(np.int8), held_binary, held_raw)})
        saved[f"outer{n}_meta"] = state
    if not np.isfinite(pooled_raw).all() or not np.isfinite(source_oof).all() or np.any(pooled_binary < 0):
        raise ValueError("incomplete pooled validation")
    result = {"per_outer": records, "pooled": competition_metrics(y, pooled_binary, pooled_raw)}
    np.savez_compressed(out / "nested_stack7_validation.npz", item_id=ids, labels=y,
                        raw=pooled_raw, binary=pooled_binary, base7_oof=source_oof)
    (out / "nested_stack7_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return {"raw": pooled_raw, "binary": pooled_binary, "base7_oof": source_oof,
            "records": records, "metrics": result["pooled"]}


def run_full_refits(test_ids, recipe_hash, seed=42, sources=None, parts=None):
    """Run/resume seven full-data source fits; historical full seed is 42."""
    _, raw_train_ids, _, all_sources, _, _ = _context()
    train_ids = sorted(raw_train_ids.tolist())
    selected = list(all_sources if sources is None else sources)
    if len(set(selected)) != len(selected) or not set(selected).issubset(all_sources):
        raise ValueError("sources must be a unique subset of the seven sources")
    merged = {} if parts is None else dict(parts)
    if not set(merged).issubset(all_sources):
        raise ValueError("parts contains an unknown source")
    for source in selected:
        merged[source] = run_source_job(source, train_ids, list(test_ids), seed,
                                        "full", "full_" + source, recipe_hash)
    return merged


def stack_full_refit_parts(parts):
    """Assemble the seven source arrays after CPU/GPU cells have both finished."""
    _, _, _, sources, _, _ = _context()
    if set(parts) != set(sources):
        raise ValueError("all seven full-refit source arrays are required")
    rows = {len(np.asarray(parts[source])) for source in sources}
    if len(rows) != 1:
        raise ValueError("full-refit source row counts differ")
    return np.stack([_validate_probability(parts[source], range(next(iter(rows))))
                     for source in sources], axis=2)


def fit_deployment_stack(base7_oof, outer_fold):
    """Cross-fit final meta for deployment calibration, then fit meta on all rows."""
    labels, _, _, _, targets, out = _context()
    canonical_ids = np.asarray(sorted(labels.index.astype(str).tolist()), dtype=str)
    y = labels.loc[canonical_ids, targets].to_numpy(np.int8)
    x, fold = np.asarray(base7_oof, np.float64), np.asarray(outer_fold, int)
    if x.shape != (len(y), 11, 7) or fold.shape != (len(y),) or set(fold) != {0, 1, 2}:
        raise ValueError("invalid deployment inputs")
    crossfit = np.full((len(y), 11), np.nan)
    for k in range(3):
        state = fit_same_label_meta(x[fold != k], y[fold != k], 42 + k)
        crossfit[fold == k] = predict_same_label_meta(state, x[fold == k])
    recipe = fit_block_calibration(y, crossfit, crossfit[:, :10], targets)
    final_state = fit_same_label_meta(x, y, 42)
    payload = {"schema": "stack7_native_deployment_v1", "sources": list(SOURCES),
               "targets": list(targets), "meta": final_state, "calibration": recipe,
               "training_ids_sha256": _ids_hash(canonical_ids.tolist()),
               "base7_oof_sha256": _array_hash(x), "crossfit_raw_sha256": _array_hash(crossfit)}
    (out / "deployment_stack.json").write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(out / "deployment_crossfit.npz", item_id=canonical_ids,
                        outer_fold=fold, raw=crossfit,
                        binary=apply_block_calibration(crossfit, crossfit[:, :10], recipe))
    return payload


def export_submission(test_ids, test_parts, deployment, submission_path=None):
    """Apply the final meta and frozen deployment recipe to canonical test IDs."""
    _, _, _, sources, targets, out = _context()
    test_ids = list(map(str, test_ids))
    if len(test_ids) != len(set(test_ids)): raise ValueError("duplicate test IDs")
    parts = np.asarray(test_parts, np.float64)
    if parts.shape != (len(test_ids), 11, 7) or not np.isfinite(parts).all():
        raise ValueError("test source tensor must be finite N x 11 x 7")
    raw = predict_same_label_meta(deployment["meta"], parts)
    binary = apply_block_calibration(raw, raw[:, :10], deployment["calibration"])
    plain_targets = [name.removeprefix("OUTPUT:") for name in targets]
    if len(set(plain_targets)) != 11:
        raise ValueError("target names do not map uniquely to submission columns")
    frame = pd.DataFrame(binary, columns=plain_targets)
    frame.insert(0, "item_id", test_ids)
    path = Path(submission_path) if submission_path is not None else out / "submission.csv"
    prediction_path = out / "submission_predictions.npz"
    if path.exists():
        old = pd.read_csv(path, dtype={"item_id": str})
        same_csv = (old.columns.tolist() == frame.columns.tolist()
                    and old["item_id"].tolist() == test_ids
                    and np.array_equal(old[plain_targets].to_numpy(), binary))
        if not same_csv:
            raise FileExistsError("existing submission differs from recomputed output: " + str(path))
        if not prediction_path.is_file():
            raise FileExistsError("existing submission lacks its prediction archive: " + str(prediction_path))
        with np.load(prediction_path, allow_pickle=False) as z:
            same = (z.files == ["item_id", "source_probability", "stack7_probability", "stack7_binary"]
                    and z["item_id"].astype(str).tolist() == test_ids
                    and np.array_equal(z["source_probability"], parts)
                    and np.array_equal(z["stack7_probability"], raw)
                    and np.array_equal(z["stack7_binary"], binary))
        if not same:
            raise FileExistsError("existing submission prediction archive differs")
        return frame
    frame.to_csv(path, index=False)
    np.savez_compressed(prediction_path, item_id=np.asarray(test_ids, dtype=str),
                        source_probability=parts, stack7_probability=raw, stack7_binary=binary)
    return frame


def run_native_stack7(test_ids, recipe_hash, expected_fold_ids_sha256=None):
    """Convenience orchestration; notebook cells may call each stage separately."""
    plan = get_nested_plan(expected_fold_ids_sha256=expected_fold_ids_sha256)
    jobs = run_nested_sources(plan, recipe_hash)
    validation = evaluate_nested_stack7(plan, jobs)
    fold_by_id = {}
    for outer in plan["outer_splits"]:
        fold_by_id.update({x: outer["outer"] for x in outer["held_ids"]})
    canonical_ids = np.asarray(plan["item_ids"], dtype=str)
    folds = np.asarray([fold_by_id[x] for x in canonical_ids])
    # evaluate_nested_stack7 arrays follow TRAIN_LABELS order by construction.
    deployment = fit_deployment_stack(validation["base7_oof"], folds)
    full_parts = run_full_refits(test_ids, recipe_hash, seed=42)
    return export_submission(test_ids, stack_full_refit_parts(full_parts), deployment)
