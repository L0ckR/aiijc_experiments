from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .config import TARGET_COLUMNS
from .normal_reflection import RandomForegroundNormalFlip, flip_normalized_foreground
from .reflection_protocol import validate_mode

IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)


class RandomNormalMapHorizontalFlip(torch.nn.Module):
    """Legacy reflection, including background inversion; retained for replay."""
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= .5: return image
        image = image.flip(-1).clone()
        image[0] = (1.0 - image[0]) if image.is_floating_point() and float(image.max()) <= 1.5 else (255 - image[0])
        return image


def flip_normalized_normal_maps(images: torch.Tensor, mode='legacy') -> torch.Tensor:
    """Explicit reflection mode; legacy default preserves historical callers."""
    validate_mode(mode)
    if mode == 'none':
        return images
    if mode == 'foreground':
        return flip_normalized_foreground(images, IMAGENET_MEAN, IMAGENET_STD)
    result = images.flip(-1).clone()
    result[:, :, 0] = (1 - 2 * IMAGENET_MEAN[0]) / IMAGENET_STD[0] - result[:, :, 0]
    return result


def split_six_views(image: Image.Image) -> list[Image.Image]:
    """Split the organizer contact sheet into six approximately square views."""
    width, height = image.size
    layouts = [(3, 2), (2, 3), (6, 1), (1, 6)]
    columns, rows = min(layouts, key=lambda grid: abs(np.log((width / grid[0]) / (height / grid[1]))))
    views = []
    for row in range(rows):
        for column in range(columns):
            left, right = round(column * width / columns), round((column + 1) * width / columns)
            top, bottom = round(row * height / rows), round((row + 1) * height / rows)
            views.append(image.crop((left, top, right, bottom)))
    if len(views) != 6: raise RuntimeError(f"Unable to split image size {image.size} into 6 views")
    return views


def build_transform(image_size: int, train: bool, normal_flip_mode='legacy'):
    # Object occupancy is itself a target (`scale`), so geometric crop/scale augmentation
    # would corrupt labels. Photometric augmentation and reflection preserve all defects.
    validate_mode(normal_flip_mode)
    augmentation = [v2.Resize((image_size, image_size), antialias=True)]
    if train and normal_flip_mode != 'none':
        augmentation += [RandomForegroundNormalFlip() if normal_flip_mode == 'foreground'
                         else RandomNormalMapHorizontalFlip()]
    return v2.Compose([
        v2.ToImage(), *augmentation, v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class MultiViewDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_index: dict[str, Path], geometry: pd.DataFrame,
                 image_size: int = 224, train: bool = False, normal_flip_mode='legacy'):
        self.frame = frame.reset_index(drop=True).copy(); self.frame["item_id"] = self.frame.item_id.astype(str)
        self.image_index = image_index
        self.transform = build_transform(image_size, train, normal_flip_mode)
        geometry = geometry.copy(); geometry["item_id"] = geometry.item_id.astype(str)
        geometry = geometry.set_index("item_id").replace([np.inf, -np.inf], 0)
        self.feature_names = [c for c in geometry.columns if c != "feature_error"]
        self.geometry = geometry.reindex(self.frame.item_id)[self.feature_names].fillna(0).to_numpy(np.float32, copy=True)
        self.has_targets = set(TARGET_COLUMNS).issubset(self.frame.columns)

    def __len__(self): return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]; item_id = str(row.item_id)
        with Image.open(self.image_index[item_id]) as source:
            views = torch.stack([self.transform(view.convert("RGB")) for view in split_six_views(source)])
        result = {"images": views, "geometry": torch.from_numpy(self.geometry[index]), "item_id": item_id}
        if self.has_targets:
            result["target"] = torch.tensor(row[TARGET_COLUMNS].to_numpy(np.float32))
        return result
