"""
3D-PAQA evaluator — end-to-end inference example.

    glb mesh  ->  11-ch surface point cloud  ->  voxelize/collate  ->  6 scores

Requirements
------------
* The model architecture lives in the QT repo:  https://github.com/JiHyuk-Byun/QT
  Clone it and make it importable (so `import qt.models`, `import qt.data` work).
* Environment: torch 2.1+cu118, spconv, flash-attn, torch-scatter/sparse/cluster,
  trimesh, safetensors, huggingface_hub.  (see QT/requirements.txt)

Usage
-----
    export QT_ROOT=/path/to/QT
    python inference_example.py path/to/asset.glb

Notes
-----
The voxelization + collate MUST match training (grid_size=0.02, FNV hash, feat order
[coord,color,normal,metallic,roughness]).  We reuse QT's own ObjaverseDataModule to
guarantee that, pointing it at a one-row temp CSV.  Only training-time augmentation
is disabled.
"""
import csv
import json
import os
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

from mesh2pc import glb_to_npy_dict  # shipped alongside this file

REPO = "JiHyuk-Byun/3D-PAQA-evaluator"
CRITERIA = ["geometry", "texture", "material", "plausibility", "artifact", "preference"]


def _qt_on_path():
    qt = os.environ.get("QT_ROOT")
    if not qt or not os.path.isdir(os.path.join(qt, "qt")):
        raise RuntimeError("set QT_ROOT to a clone of https://github.com/JiHyuk-Byun/QT")
    if qt not in sys.path:
        sys.path.insert(0, qt)


def build_model():
    _qt_on_path()
    from qt.models import PointTransformerV3
    cfg = json.load(open(hf_hub_download(REPO, "config.json")))
    model = PointTransformerV3(**cfg["model_args"])
    sd = load_file(hf_hub_download(REPO, "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    return model.cuda().eval(), cfg


def score_glb(glb_path, n_sample=150_000):
    _qt_on_path()
    from qt.data import ObjaverseDataModule
    from omegaconf import OmegaConf

    model, cfg = build_model()

    data, _meta = glb_to_npy_dict(glb_path, n_sample)
    for k in ("coord", "normal"):
        assert np.isfinite(data[k]).all(), f"{k} has NaN/inf — regenerate mesh"

    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "asset.npy"), data, allow_pickle=True)
        csv_path = os.path.join(tmp, "split.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id"] + CRITERIA)
            w.writerow(["asset.npy"] + [0.0] * len(CRITERIA))

        # reuse QT's exact preprocessing (grid_size 0.02, feat order, collate)
        dcfg = OmegaConf.create({
            "_target_": "qt.data.ObjaverseDataModule",
            "root_dir": tmp, "train_split": csv_path, "test_split": csv_path,
            "criterion": CRITERIA, "batch_size": 1, "eval_batch_size": 1, "num_workers": 0,
            "dataset_config": {
                "manual_seed": 123456,
                "keys": ["coord", "grid_coord", "mos", "id"],
                "feat_keys": ["coord", "color", "normal", "metallic", "roughness"],
                "grid_size": 0.02, "hash_type": "fnv", "return_grid_coord": True,
                "augments": None,
            },
        })
        dm = ObjaverseDataModule(**OmegaConf.to_container(dcfg, resolve=True))
        ds = dm._get_dataset(is_train=False)
        batch = dm._collate_fn([ds[0]])
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch).float().cpu().numpy()[0]

    return {c: float(out[i]) for i, c in enumerate(CRITERIA)}


if __name__ == "__main__":
    scores = score_glb(sys.argv[1])
    print(json.dumps(scores, indent=2))
