"""Execute a fixed SigLIP control / nested-hardcase pair and compare held predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_single_models import evaluate
from scripts.evaluate_image_candidate import calibration_splits
from src.config import TARGET_COLUMNS
from src.metrics import competition_score


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out, models = Path(cfg["output"]), Path(cfg["models"])
    if (out / "results.json").exists() or models.exists():
        raise FileExistsError("New experiment outputs required")
    for source in (cfg["head"], cfg["weights"]):
        if not Path(source).is_file():
            raise FileNotFoundError(source)
    models.mkdir(parents=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    commands = []
    started_at = now()
    for arm in ("smoke", "control", "weighted"):
        command = [sys.executable, "-u", "scripts/finetune_dinov2.py", "--head", cfg["head"],
                   "--backbone", cfg["backbone"], "--output", str(models / arm),
                   "--epochs", "3", "--stop-after-epochs", "1", "--batch-size", "1",
                   "--accumulation", "2" if arm == "smoke" else "8", "--unfreeze-blocks", "4",
                   "--gradient-checkpointing", "--gpu-memory-gib", "10", "--loss", "metric", "--workers", "2"]
        if arm != "control":
            command.extend(["--quality-sample-weights", cfg["weights"]])
        if arm == "smoke":
            command.extend(["--smoke-steps", "2"])
        commands.append({"arm": arm, "argv": command, "started_at": now()})
        (out / "executed_commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        status = {"phase": arm, "execution_status": "running", "started_at": started_at,
                  "updated_at": now(), "log": str(out / f"{arm}.log")}
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status), flush=True)
        with (out / f"{arm}.log").open("x") as log:
            try:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError as error:
                status.update(execution_status="failed", exit_code=error.returncode, updated_at=now())
                (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
                raise
        commands[-1]["finished_at"] = now()
    (out / "executed_commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    frame = pd.read_csv(cfg["labels"], dtype={"item_id": str}).set_index("item_id")
    folds = pd.read_csv(cfg["folds"], dtype={"item_id": str}).set_index("item_id").fold
    ids = folds.index[folds == cfg["fold"]]
    y = frame.loc[ids, TARGET_COLUMNS].to_numpy()
    probabilities = {}
    for arm in ("control", "weighted"):
        table = pd.read_csv(models / arm / f'oof_epoch_1_fold_{cfg["fold"]}.csv', dtype={"item_id": str}).set_index("item_id")
        if not table.index.is_unique or set(table.index) != set(ids):
            raise ValueError("Held prediction ID coverage mismatch")
        probabilities[arm] = table.loc[ids, ["p_" + c for c in TARGET_COLUMNS]].to_numpy()
    # A diagnostic isolates quality from backbone-induced changes to other outputs.
    probabilities["weighted_quality_fixed_defects"] = np.column_stack([
        probabilities["control"][:, :10], probabilities["weighted"][:, 10]])
    splits = calibration_splits(y)
    evaluations, binary, comparisons = {}, {}, {}
    for arm, p in probabilities.items():
        evaluations[arm], binary[arm] = evaluate(y, p, splits)
        evaluations[arm]["quality_ap"] = float(average_precision_score(y[:, 10], p[:, 10]))
    rng = np.random.default_rng(2026)
    for arm in ("weighted", "weighted_quality_fixed_defects"):
        delta = evaluations[arm]["cross_calibrated"]["score"] - evaluations["control"]["cross_calibrated"]["score"]
        bootstrap = []
        for _ in range(1000):
            ix = rng.integers(0, len(ids), len(ids))
            bootstrap.append(competition_score(y[ix], binary[arm][ix])["score"] - competition_score(y[ix], binary["control"][ix])["score"])
        old, new, truth = binary["control"][:, 10], binary[arm][:, 10], y[:, 10].astype(bool)
        comparisons[arm] = {"delta_score": delta, "paired_bootstrap95": np.quantile(bootstrap, [.025, .975]).tolist(),
            "corrected_fn": int((truth & ~old & new).sum()), "corrected_fp": int((~truth & old & ~new).sum()),
            "introduced_fn": int((truth & old & ~new).sum()), "introduced_fp": int((~truth & ~old & new).sum())}
    np.savez_compressed(out / "crosscal_predictions.npz", ids=ids.to_numpy(str), y=y, **binary)
    sources = [args.config, cfg["head"], cfg["weights"], "scripts/finetune_dinov2.py", "src/quality_sample_weights.py", __file__]
    hashes = {}
    for path in sources:
        with open(path, "rb") as stream:
            hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"rows": len(ids), "fold": cfg["fold"], "evaluations": evaluations, "comparisons": comparisons,
              "started_at": started_at, "finished_at": now(), "source_sha256": hashes,
              "limitations": "Fixed newly trained warm start and fixed one-epoch pair; inner teachers exclude outer fold1. Original folds have been reused during project development. Cross-calibration separates threshold fitting from each evaluated third. No LB prediction or submission."}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "status.json").write_text(json.dumps({"execution_status": "completed", "updated_at": now(), "results": str(out / "results.json")}, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
