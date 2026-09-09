"""Wait for the authorized full fits, then build and independently audit submission."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main(config_path):
    cfg = json.loads(config_path.read_text())
    common_path = Path(cfg["common_config"])
    common = json.loads(common_path.read_text())
    root = Path(common["report"])
    status_path = root / "finalizer_status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    state = {"status": "waiting", "pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
             "config_sha256": sha(config_path), "commands": []}
    write(status_path, state)

    def validate_pins():
        for path, digest in cfg["input_sha256"].items():
            if sha(path) != digest:
                raise ValueError("finalizer pinned input changed: " + path)

    def run(name, arguments):
        validate_pins()
        command = [sys.executable, *arguments]
        log = root / ("finalize_" + name + ".log")
        state.update(status="running", phase=name)
        with log.open("x") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            row = {"phase": name, "command": command, "pid": process.pid, "log": str(log)}
            state["commands"].append(row); write(status_path, state)
            row["exit_code"] = process.wait()
        write(status_path, state)
        if row["exit_code"] != 0:
            raise RuntimeError("finalization step failed: " + name)

    try:
        validate_pins()
        deadline = time.monotonic() + cfg["maximum_wait_seconds"]
        while True:
            for filename in ("gpu_queue_status.json", "CPU_LAUNCH.json", "META_LAUNCH.json"):
                path = root / filename
                if path.exists() and json.loads(path.read_text()).get("status") in ("failed", "interrupted"):
                    raise RuntimeError("upstream lane failed: " + filename)
            ready = [s for s in common["sources"] if (root / "independent_audits" / ("full_" + s) / "replay.json").exists()]
            meta_ready = (root / "meta_fit" / "results.json").exists()
            state.update(ready_sources=ready, meta_ready=meta_ready, checked_at=datetime.now(timezone.utc).isoformat())
            write(status_path, state)
            if len(ready) == 7 and meta_ready:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("full refit did not complete within registered wait budget")
            time.sleep(30)
        run("package", [cfg["package_runner"], "--config", str(common_path)])
        meta = root / "meta_fit" / "meta.joblib"
        meta_result = json.loads((root / "meta_fit" / "results.json").read_text())
        if meta_result["meta_sha256"] != sha(meta) or meta_result["config_sha256"] != sha(root / "meta_config.json"):
            raise ValueError("saved final meta lineage differs")
        package = root / "test_source_package.npz"
        export_path = root / "export_config.json"
        output = root / "submission.csv"
        raw = root / "submission_predictions.npz"
        export = {"sources": common["sources"], "template": cfg["template"], "meta": str(meta),
                  "test_package": {"path": str(package), "ids_key": "item_id", "source_keys": common["sources"]},
                  "output": str(output), "raw_output": str(raw), "export_metadata": str(root / "export_metadata.json"),
                  "input_sha256": {path: sha(path) for path in [str(meta), str(package), cfg["template"], cfg["export_runner"],
                                        "scripts/build_refit_seven_meta.py", "src/block_calibration_v2.py", "src/config.py"]}}
        with export_path.open("x") as stream:
            json.dump(export, stream, indent=2); stream.write("\n")
        run("export", [cfg["export_runner"], "--config", str(export_path)])
        run("validate", ["scripts/validate_submission.py", str(output), "--data", common["data_root"], "--test-ids", common["test_ids"]])
        audit_path = root / "SUBMISSION_AUDIT.json"
        run("audit", [cfg["audit_runner"], "--config", str(common_path), "--meta", str(meta), "--predictions", str(raw),
                      "--submission", str(output), "--output", str(audit_path)])
        audit = json.loads(audit_path.read_text())
        if audit["status"] != "PASS" or audit["rows"] != common["expected_test_rows"]:
            raise ValueError("final submission audit failed")
        state.update(status="completed", phase="done", completed_at=datetime.now(timezone.utc).isoformat(),
                     submission=str(output), submission_sha256=sha(output), audit=str(audit_path), audit_sha256=sha(audit_path))
        write(status_path, state)
        write(root / "results.json", {"status": "completed", "submission": str(output), "submission_sha256": sha(output),
              "rows": audit["rows"], "base_sources": common["sources"], "full_train_rows": common["expected_train_rows"],
              "replay": "All669 test rows replayed from each of seven saved base producers; final coefficients and binary CSV replayed independently.",
              "independent_audit": str(audit_path), "local_score": None, "lb_score": None,
              "nested_reference_score": 14.252818100693684, "nested_reference_role": "prior model-family evaluation, not a new score of this refit"})
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=datetime.now(timezone.utc).isoformat())
        write(status_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True, type=Path)
    main(parser.parse_args().config)
