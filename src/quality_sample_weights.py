"""Strict object alignment for externally cross-fitted quality loss weights."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def load_quality_loss_weights(path, train_ids):
    ids = [str(x) for x in train_ids]
    frame = pd.read_csv(path, dtype={"item_id": str})
    if not {"item_id", "quality_loss_weight"}.issubset(frame.columns):
        raise ValueError("Quality weight CSV needs item_id and quality_loss_weight")
    if len(ids) != len(set(ids)) or not frame.item_id.is_unique:
        raise ValueError("Duplicate training or weight IDs")
    if set(frame.item_id) != set(ids):
        raise ValueError("Quality weight IDs must exactly match training IDs, excluding every held object")
    values = frame.set_index("item_id").loc[ids, "quality_loss_weight"].to_numpy(np.float32)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Quality weights must be finite and strictly positive")
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(zip(ids, values.tolist())), {"path": str(path), "sha256": digest,
        "train_rows": len(ids), "minimum": float(values.min()), "maximum": float(values.max()),
        "mean": float(values.mean()), "applies_to": "quality loss only"}
