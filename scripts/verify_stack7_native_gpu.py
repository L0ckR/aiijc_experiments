"""Bounded authoring check of actual visible notebook code on the local GPU.

Shortened epochs/batches are resource checks only and never alter the notebook.
This test script is not an input or dependency of the delivered notebook.
"""
from pathlib import Path
import hashlib
import json
import tempfile
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/ensembles/reports/20260911_stack7_native_notebook_r01"


def main():
    started = time.monotonic()
    notebook_path = ROOT / "notebooks/stack7_native_colab.ipynb"
    notebook = json.loads(notebook_path.read_text())
    ns = {"__name__": "native_notebook_gpu_check"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and set(cell["metadata"]["tags"]) & {"imports", "definitions", "configuration"}:
            exec(compile("".join(cell["source"]), cell["id"], "exec"), ns)
    with tempfile.TemporaryDirectory(prefix="stack7_native_gpu_") as temporary:
        temp = Path(temporary)
        data = ns["prepare_raw_data"](ROOT / "data/AIC_data", temp)
        train_ids, test_ids = sorted(data["train_ids"])[:16], data["test_ids"][:2]
        data["train_ids"], data["test_ids"] = train_ids, test_ids
        data["train_labels"] = data["train_labels"].loc[train_ids]
        data["paths"] = {split: {i: data["paths"][split][i] for i in ids}
                         for split, ids in (("train", train_ids), ("test", test_ids))}
        data["image_index"] = {i: data["image_index"][i] for i in train_ids + test_ids}
        tables = ns["build_geometry_tables"](data, workers=2)
        weights = {}
        for source, recipe in ns["NEURAL_RECIPES"].items():
            weights[source] = str(Path.home() / ".cache/huggingface/hub" /
                ("models--timm--" + recipe["backbone"]) / "snapshots" /
                recipe["pretrained_revision"] / "model.safetensors")
        results = {}
        descriptors = {}
        for source in ("dino_current", "siglip_current"):
            print("Native frozen extraction:", source, flush=True)
            descriptors[source] = ns["extract_native_descriptors"](source, data, weights, temp, workers=0)
            native = np.load(descriptors[source]["path"])
            folder = ROOT / "data" / ("dinov2_b336" if source == "dino_current" else "siglip2_so400m384")
            old_ids = pd.read_csv(folder / "train_ids.csv").item_id.tolist()
            reference = np.load(folder / "train.npy", mmap_mode="r")[[old_ids.index(i) for i in train_ids]]
            delta = float(np.max(np.abs(native[:len(train_ids)].astype(float) - reference.astype(float))))
            results[source] = {"frozen_descriptors_shape": list(native.shape),
                               "historical_frozen_cache_max_abs_delta": delta}
            ns["NEURAL_RECIPES"][source] = {**ns["NEURAL_RECIPES"][source],
                                             "warm_epochs": 1, "epochs": 1, "batch_size": 2}
            prediction = ns["fit_neural_source"](source, tables, data["train_labels"],
                data["image_index"], descriptors, weights, train_ids, test_ids, 42,
                temp / source, workers=0)
            replay = ns["replay_neural_source"](temp / source / "model.pt", data["image_index"],
                                               weights, tables, test_ids, workers=0)
            np.testing.assert_allclose(replay, prediction, atol=1e-6, rtol=1e-5)
            results[source].update(checkpoint_replay_max_abs_delta=float(np.max(np.abs(replay-prediction))),
                                   probability_shape=list(prediction.shape))
        source = "convnext_base"
        ns["NEURAL_RECIPES"][source] = {**ns["NEURAL_RECIPES"][source], "epochs": 1, "batch_size": 2}
        prediction = ns["fit_neural_source"](source, tables, data["train_labels"],
            data["image_index"], descriptors, weights, train_ids, test_ids, 42, temp / source, workers=0)
        replay = ns["replay_neural_source"](temp / source / "model.pt", data["image_index"],
                                           weights, tables, test_ids, workers=0)
        np.testing.assert_allclose(replay, prediction, atol=1e-6, rtol=1e-5)
        results[source] = {"checkpoint_replay_max_abs_delta": float(np.max(np.abs(replay-prediction))),
                           "probability_shape": list(prediction.shape)}
        result = {"status": "passed", "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
                  "train_rows": 16, "test_rows": 2, "geometry_shapes": {k: list(tables[k].shape) for k in ("train", "test", "raw_train")},
                  "resource_only_overrides": {"warm_epochs": 1, "image_epochs": 1, "batch_size": 2, "workers": 0},
                  "full_leader_training_executed": False, "new_competition_score": None,
                  "elapsed_seconds": time.monotonic()-started, "sources": results}
        (RUN / "NATIVE_GPU_SMOKE.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
