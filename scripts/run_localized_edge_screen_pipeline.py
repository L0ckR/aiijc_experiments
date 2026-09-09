"""Run a preregistered extraction then bind final feature hashes before the fixed head fit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = Path(config["report"])
    for path, expected in config["input_sha256"].items():
        if sha(path) != expected:
            raise ValueError("Pinned pipeline source changed: " + path)
    state_path = out / "execution.json"
    if state_path.exists():
        raise FileExistsError("Inspect existing pipeline state before continuing its child stages")
    start = time.monotonic()

    def state(stage, status, **extra):
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"stage": stage, "status": status, "seconds": time.monotonic() - start, **extra}, indent=2) + "\n")
        tmp.replace(state_path)

    extract_command = [sys.executable, "-u", "scripts/extract_localized_edge_dino.py", "--config", config["extract_config"]]
    state("extract", "starting", command=extract_command)
    with (out / "extract.log").open("a") as log:
        child = subprocess.Popen(extract_command, stdout=log, stderr=subprocess.STDOUT)
        state("extract", "running", pid=child.pid, command=extract_command)
        code = child.wait()
    if code:
        state("extract", "failed", returncode=code)
        raise SystemExit(code)
    cache = Path(json.loads(Path(config["extract_config"]).read_text())["output"])
    marker = json.loads((cache / "complete.json").read_text())
    if marker.get("status") != "completed" or marker.get("rows") != 3074 or marker.get("done") != 3074:
        state("extract", "failed", reason="Incomplete feature marker")
        raise ValueError("No training on incomplete extraction")
    # All modelling choices were pinned before extraction. Bind only artifact hashes here.
    head = json.loads(Path(config["head_template"]).read_text())
    for name in ["complete.json", "ids.csv", "normal_features.npy", "overlay_features.npy", "edge_scalar.npy"]:
        head["input_sha256"][str(cache / name)] = sha(cache / name)
    head_path = out / "head_config.json"
    if head_path.exists():
        raise FileExistsError("Do not overwrite an earlier training config")
    head_path.write_text(json.dumps(head, indent=2) + "\n")
    command = [sys.executable, "-u", "scripts/benchmark_localized_edge_head.py", "--config", str(head_path)]
    state("head", "starting", command=command, head_config_sha256=sha(head_path))
    with (out / "train.log").open("a") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        state("head", "running", command=command, pid=child.pid, head_config_sha256=sha(head_path))
        code = child.wait()
    if code:
        state("head", "failed", returncode=code)
        raise SystemExit(code)
    results = Path(head["output"]) / "results.json"
    if not results.exists() or json.loads(results.read_text()).get("status") != "completed":
        state("head", "failed", reason="Missing completed result")
        raise ValueError("Head process did not produce completed metrics")
    state("completed", "completed", results=str(results), results_sha256=sha(results))


if __name__ == "__main__":
    main()
