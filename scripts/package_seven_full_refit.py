"""Assemble full-refit test inputs only after every saved-model replay passes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS
from src.input_contracts import read_item_ids
from src.nested_seven_contract import SOURCES, ids_sha256


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_array(path, expected_ids):
    with np.load(path, allow_pickle=False) as data:
        ids = data["item_id"].astype(str).tolist()
        probability = data["probability"].copy()
    if ids != expected_ids or probability.shape != (len(ids), 11):
        raise ValueError("prediction IDs, order or shape mismatch: " + str(path))
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("invalid probabilities: " + str(path))
    return probability


def check_replay(replay, source, ids, prediction_sha, report_sha):
    if replay.get("source") != source or replay.get("fit_report_sha256") != report_sha:
        raise ValueError("replay source/report lineage mismatch")
    if source in ("stat_current", "convnext_geometry"):
        ok = (replay.get("status") == "PASS" and replay.get("label_free") is True
              and replay.get("rows") == len(ids) and replay.get("max_abs_delta", float("inf")) <= 1e-12
              and replay.get("prediction_sha256") == prediction_sha)
    else:
        ok = (replay.get("status") == "completed" and replay.get("passed") is True
              and replay.get("labels_read") is False and replay.get("fit_performed") is False
              and replay.get("item_id") == ids and replay.get("raw_max_abs", float("inf")) <= 1e-6
              and replay.get("predictions_sha256") == prediction_sha)
    if not ok:
        raise ValueError("complete saved-model replay gate failed: " + source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["sources"] != list(SOURCES):
        raise ValueError("source order differs from validated stack")
    root = Path(config["report"])
    output, manifest_path = root / "test_source_package.npz", root / "test_source_manifest.json"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite test package")
    train_ids, ids = read_item_ids(config["labels"]), read_item_ids(config["test_ids"])
    if len(train_ids) != config["expected_train_rows"] or len(ids) != config["expected_test_rows"] or set(train_ids) & set(ids):
        raise ValueError("authoritative full train/test contract mismatch")
    package, evidence = {"item_id": np.asarray(ids, dtype=str)}, []
    for source in SOURCES:
        job_path = root / "jobs" / f"full_{source}.json"
        job = json.loads(job_path.read_text())
        if (job["source"] != source or job["fit_ids"] != train_ids or job["predict_ids"] != ids
                or job["fit_ids_sha256"] != ids_sha256(train_ids) or job["predict_ids_sha256"] != ids_sha256(ids)):
            raise ValueError("job full-data lineage mismatch: " + source)
        fit_dir = Path(job["output_dir"])
        report_path, prediction_path = fit_dir / "fit_report.json", fit_dir / "predictions.npz"
        report = json.loads(report_path.read_text())
        if report["status"] != "completed" or report["source"] != source or report["job_id"] != job["id"]:
            raise ValueError("incomplete or wrong producer")
        if report.get("columns", report.get("target_columns")) != TARGET_COLUMNS:
            raise ValueError("target order differs from validated stack")
        if report.get("train_rows", report.get("fit_rows")) != len(train_ids) or report["predict_rows"] != len(ids):
            raise ValueError("producer is not a full-data fit")
        prediction_sha, report_sha = sha(prediction_path), sha(report_path)
        if report.get("predictions_sha256", report.get("prediction_sha256")) != prediction_sha:
            raise ValueError("prediction hash mismatch")
        replay_path = root / "independent_audits" / job["id"] / "replay.json"
        replay = json.loads(replay_path.read_text())
        check_replay(replay, source, ids, prediction_sha, report_sha)
        probability = checked_array(prediction_path, ids)
        csv_path = fit_dir / "probabilities.csv"
        if sha(csv_path) != report["probabilities_csv_sha256"]:
            raise ValueError("probabilities CSV hash mismatch")
        csv = pd.read_csv(csv_path, dtype={"item_id": str})
        columns = ["item_id", *["p_" + c for c in TARGET_COLUMNS]]
        if csv.columns.tolist() != columns or csv.item_id.tolist() != ids or not np.array_equal(csv[columns[1:]].to_numpy(np.float32), probability):
            raise ValueError("probabilities CSV does not replay exactly")
        package[source] = probability
        evidence.append({"source": source, "job": str(job_path), "job_sha256": sha(job_path),
                         "fit_report": str(report_path), "fit_report_sha256": report_sha,
                         "prediction": str(prediction_path), "prediction_sha256": prediction_sha,
                         "replay": str(replay_path), "replay_sha256": sha(replay_path)})
    np.savez_compressed(output, **package)
    manifest = {"status": "PASS", "rows": len(ids), "training_rows_per_source": len(train_ids),
                "sources": list(SOURCES), "target_columns": TARGET_COLUMNS, "test_ids_sha256": ids_sha256(ids),
                "sources_evidence": evidence, "package": str(output), "package_sha256": sha(output),
                "config_sha256": sha(args.config), "runner_sha256": sha(__file__)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "package": str(output), "rows": len(ids)}))


if __name__ == "__main__":
    main()
