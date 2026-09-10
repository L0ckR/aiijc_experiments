"""Native notebook neural definitions. This file is a build-time source only.
The delivered notebook contains these definitions as ordinary visible cells.
"""
import gc
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.transforms import InterpolationMode, v2
import timm
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)


class RandomNormalMapHorizontalFlip(torch.nn.Module):
    """Legacy reflection, including background inversion; retained for replay."""
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= .5: return image
        image = image.flip(-1).clone()
        image[0] = (1.0 - image[0]) if image.is_floating_point() and float(image.max()) <= 1.5 else (255 - image[0])
        return image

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

class FrozenViewHead(nn.Module):
    def __init__(self, image_dim=1536, geometry_dim=408, targets=11, width=256, view_positions=False, context_blocks=0, geometry_film=False, film_control=False):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(image_dim),nn.Linear(image_dim,width),nn.GELU())
        self.view_position=nn.Parameter(torch.zeros(1,6,width)) if view_positions else None
        self.attention=nn.Linear(width,targets)
        self.class_weight=nn.Parameter(torch.randn(targets,width)*.02)
        self.class_bias=nn.Parameter(torch.zeros(targets))
        self.geometry=nn.Sequential(nn.LayerNorm(geometry_dim),nn.Linear(geometry_dim,128),nn.GELU())
        self.global_head=nn.Sequential(nn.LayerNorm(3*width+128),nn.Dropout(.35),
            nn.Linear(3*width+128,512),nn.GELU(),nn.Dropout(.35),nn.Linear(512,targets))
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,2*width,
            dropout=.1,activation='gelu',batch_first=True),context_blocks) if context_blocks else None
        if film_control and not geometry_film:raise ValueError('FiLM control requires FiLM')
        self.film_control=film_control
        self.film=nn.Linear(128,2*width) if geometry_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self,views,geometry,return_count=False):
        encoded=self.project(views)
        geometry_encoded=self.geometry(geometry)
        if self.film is not None:
            condition=torch.zeros_like(geometry_encoded) if self.film_control else geometry_encoded
            scale,shift=self.film(condition).chunk(2,dim=-1)
            encoded=encoded*(1+scale.unsqueeze(1))+shift.unsqueeze(1)
        if self.view_position is not None:
            if encoded.shape[1] != 6:raise ValueError('Positional head requires six ordered views')
            encoded=encoded+self.view_position
        if self.context is not None:encoded=self.context(encoded)
        attention=self.attention(encoded).softmax(dim=1)
        per_class=torch.einsum('bvc,bvd->bcd',attention,encoded)
        local=(per_class*self.class_weight).sum(-1)+self.class_bias
        pooled=torch.cat([encoded.mean(1),encoded.amax(1),encoded.std(1),geometry_encoded],1)
        logits = self.global_head(pooled)+local
        if return_count:
            return logits, self.count_head(pooled)
        return logits

class MultiViewNet(nn.Module):
    def __init__(self, geometry_dim: int, n_targets: int, backbone: str = "convnext_tiny.fb_in22k_ft_in1k",
                 pretrained: bool = True, dropout: float = .3, stat_dim: int = 0):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        dim = self.backbone.num_features
        self.view_attention = nn.Sequential(nn.Linear(dim, dim // 4), nn.Tanh(), nn.Linear(dim // 4, 1))
        self.geometry_encoder = nn.Sequential(
            nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, 128), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(128, 128), nn.GELU(),
        )
        self.geometry_dim = geometry_dim
        self.stat_encoder = None
        if stat_dim:
            self.stat_encoder = nn.Sequential(nn.LayerNorm(stat_dim), nn.Linear(stat_dim, 256),
                nn.GELU(), nn.Dropout(dropout / 2), nn.Linear(256, 128))
            # Exact warm-start equivalence to the original checkpoint in eval mode.
            nn.init.zeros_(self.stat_encoder[-1].weight)
            nn.init.zeros_(self.stat_encoder[-1].bias)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 4 + 128), nn.Dropout(dropout), nn.Linear(dim * 4 + 128, 512),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(512, n_targets),
        )

    def forward(self, images: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        batch, views = images.shape[:2]
        flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        encoded = self.backbone(flat).reshape(batch, views, -1)
        weights = self.view_attention(encoded).softmax(1)
        pooled = torch.cat((encoded.mean(1), encoded.amax(1), encoded.std(1), (encoded * weights).sum(1)), dim=1)
        geom = self.geometry_encoder(geometry[:, :self.geometry_dim])
        if self.stat_encoder is not None:
            geom = geom + self.stat_encoder(geometry[:, self.geometry_dim:])
        return self.head(torch.cat((pooled, geom), dim=1))

NEURAL_RECIPES = {'siglip_current': {'kind': 'partial_vit', 'backbone': 'vit_so400m_patch16_siglip_384.v2_webli', 'image_size': 384, 'pretrained_revision': '5269a45a3c4b03a8efae511eac9bcacdf4bf55e9', 'pretrained_sha256': '542bac8ad54c1effc887315d3d6448fed01a26c900064bc47f342ed5e3e5fb62', 'epochs': 3, 'warm_epochs': 40, 'geometry': 'all_cleaned_fit_only', 'batch_size': 4, 'accumulation': 2, 'lr': None, 'weight_decay': 0.01, 'grad_scale': 1024, 'normal_flip': 'none', 'tta': 'none'}, 'dino_current': {'kind': 'partial_vit', 'backbone': 'vit_base_patch14_dinov2.lvd142m', 'image_size': 336, 'pretrained_revision': '4685c99dabffe5affac90bd99dbffd25801ae58d', 'pretrained_sha256': '55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b', 'epochs': 3, 'warm_epochs': 40, 'geometry': 'all_cleaned_fit_only', 'batch_size': 8, 'accumulation': 1, 'lr': None, 'weight_decay': 0.01, 'grad_scale': 65536, 'normal_flip': 'none', 'tta': 'none'}, 'convnext_base': {'kind': 'convnext', 'backbone': 'convnext_tiny.fb_in22k_ft_in1k', 'image_size': 224, 'pretrained_revision': 'bc48a87f119bae1b06418f5340bfa97ef75d4609', 'pretrained_sha256': '77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a', 'epochs': 8, 'warm_epochs': 0, 'geometry': 'raw87_zero_fill', 'batch_size': 8, 'accumulation': 1, 'lr': 0.0003, 'weight_decay': 0.0002, 'grad_scale': 65536, 'normal_flip': 'legacy', 'tta': 'legacy'}, 'convnext_run_a': {'kind': 'convnext', 'backbone': 'convnext_small.fb_in22k_ft_in1k', 'image_size': 320, 'pretrained_revision': 'fe6b358aa409414cdb522ae3d43a2c9922f7cc1b', 'pretrained_sha256': '2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9', 'epochs': 8, 'warm_epochs': 0, 'geometry': 'raw87_zero_fill', 'batch_size': 4, 'accumulation': 2, 'lr': 0.0003, 'weight_decay': 0.0002, 'grad_scale': 65536, 'normal_flip': 'legacy', 'tta': 'legacy'}, 'convnext_run_b': {'kind': 'convnext', 'backbone': 'convnext_base.fb_in22k', 'image_size': 320, 'pretrained_revision': '9afd4146adabf1b6e861d0f1ac2e7baa7c8dd1b7', 'pretrained_sha256': '0f09df05894c7fd1e78569daaae9e839a7b3bc5666587a08ba1d8e8cea63a8a4', 'epochs': 8, 'warm_epochs': 0, 'geometry': 'raw87_zero_fill', 'batch_size': 4, 'accumulation': 2, 'lr': 0.0003, 'weight_decay': 0.0002, 'grad_scale': 65536, 'normal_flip': 'legacy', 'tta': 'legacy'}}
