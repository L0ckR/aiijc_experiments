"""Strict MultiViewDataset for new inference paths.

This module deliberately leaves ``src.data`` unchanged for historical replay.
It keeps legacy per-feature zero imputation, while refusing an absent geometry
row or ambiguous IDs/columns before a model can consume an all-zero surrogate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import TARGET_COLUMNS
from .data import build_transform, split_six_views


def _strict_ids(frame: pd.DataFrame, *, name: str) -> list[str]:
    if "item_id" not in frame.columns or frame.columns.duplicated().any():
        raise ValueError(f"{name} requires unique columns including item_id")
    ids = frame.item_id.astype("string")
    if ids.isna().any() or (ids.str.strip().str.len() == 0).any() or not ids.is_unique:
        raise ValueError(f"{name} item_id values must be nonempty and unique")
    return ids.astype(str).tolist()


class MultiViewDatasetStrict(Dataset):
    """Versioned strict equivalent of ``MultiViewDataset`` for new runs."""

    def __init__(self, frame: pd.DataFrame, image_index: dict[str, object], geometry: pd.DataFrame,
                 image_size: int = 224, train: bool = False, normal_flip_mode: str = "legacy"):
        requested = _strict_ids(frame, name="frame")
        geometry_ids = _strict_ids(geometry, name="geometry")
        missing_geometry = sorted(set(requested) - set(geometry_ids))
        if missing_geometry:
            raise ValueError(f"geometry is missing {len(missing_geometry)} requested item_id values")
        normalized_image_ids = [str(key) for key in image_index]
        if len(normalized_image_ids) != len(set(normalized_image_ids)):
            raise ValueError("image index has duplicate item_id values after string normalization")
        missing_images = sorted(set(requested) - set(normalized_image_ids))
        if missing_images:
            raise ValueError(f"image index is missing {len(missing_images)} requested item_id values")
        feature_names = [column for column in geometry.columns if column != "item_id" and column != "feature_error"]
        if not feature_names:
            raise ValueError("geometry has no usable feature columns")
        indexed = geometry.copy()
        indexed["item_id"] = geometry_ids
        aligned = indexed.set_index("item_id").loc[requested, feature_names]
        # Preserve legacy per-cell handling for valid rows.  The guard above is
        # intentionally before this step so a missing whole row cannot become 0.
        values = aligned.replace([np.inf, -np.inf], 0).fillna(0).to_numpy(np.float32, copy=True)
        self.frame = frame.reset_index(drop=True).copy()
        self.frame["item_id"] = requested
        self.image_index = {str(key): value for key, value in image_index.items()}
        self.transform = build_transform(image_size, train, normal_flip_mode)
        self.feature_names = feature_names
        self.geometry = values
        self.has_targets = set(TARGET_COLUMNS).issubset(self.frame.columns)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]; item_id = str(row.item_id)
        with Image.open(self.image_index[item_id]) as source:
            views = torch.stack([self.transform(view.convert("RGB")) for view in split_six_views(source)])
        result = {"images": views, "geometry": torch.from_numpy(self.geometry[index]), "item_id": item_id}
        if self.has_targets:
            result["target"] = torch.tensor(row[TARGET_COLUMNS].to_numpy(np.float32))
        return result
