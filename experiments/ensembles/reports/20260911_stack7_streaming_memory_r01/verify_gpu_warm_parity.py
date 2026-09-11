"""Bounded GPU replay of old and streamed warm heads; no competition score."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import torch


def main():
    notebook_path = Path("notebooks/stack7_native_colab.ipynb")
    notebook = json.loads(notebook_path.read_text())
    namespace = {"__name__": "streaming_warm_gpu_check"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and set(cell["metadata"]["tags"]) & {
            "imports", "definitions", "configuration"
        }:
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    old_source = subprocess.check_output([
        "git", "show", "8757bdf:notebooks/_stack7_native_parts/neural_training.py"
    ], text=True)
    node = next(n for n in ast.parse(old_source).body
                if isinstance(n, ast.FunctionDef) and n.name == "native_warm_head")
    node.name = "legacy_warm_head"
    exec(compile(ast.Module(body=[node], type_ignores=[]), "legacy_warm", "exec"), namespace)
    labels = pd.read_csv("data/AIC_data/train.csv").set_index("item_id")
    results = {}
    started = time.monotonic()
    for source, folder in [("siglip_current", "siglip2_so400m384"), ("dino_current", "dinov2_b336")]:
        root = Path("data") / folder
        ids = pd.read_csv(root / "train_ids.csv").item_id.tolist()
        chosen = sorted(ids)[:83]
        descriptor = {"ids": ids, "path": root / "train.npy"}
        geometry = np.random.default_rng(27).normal(size=(len(chosen), 17)).astype("float32")
        y = labels.loc[chosen, namespace["TARGET_COLUMNS"]].to_numpy("float32", copy=True)
        namespace["NEURAL_RECIPES"][source] = {**namespace["NEURAL_RECIPES"][source], "warm_epochs": 1}
        namespace["native_seed"](42)
        old = namespace["legacy_warm_head"](source, descriptor, geometry, y, chosen, 42, lambda *a: None)
        namespace["native_seed"](42)
        new = namespace["native_warm_head"](source, descriptor, geometry, y, chosen, 42, lambda *a: None)
        assert old.keys() == new.keys()
        delta = max(float((old[key] - new[key]).abs().max()) for key in old)
        assert all(torch.equal(old[key], new[key]) for key in old), delta
        results[source] = {"objects": 83, "batches": 2, "epochs": 1,
                           "checkpoint_tensors": len(old), "max_abs_delta": delta,
                           "all_tensors_bitwise_equal": True}
    result = {"status": "passed", "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
              "scope": "actual GPU warm-head old-vs-streaming parity only; no backbone refit or competition score",
              "sources": results, "elapsed_seconds": time.monotonic() - started, "new_score": None}
    target = Path(__file__).with_name("STREAMING_GPU_WARM_PARITY.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
