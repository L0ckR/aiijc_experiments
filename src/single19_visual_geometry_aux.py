"""Predict fixed primitive geometry from visual tokens during training only."""
import numpy as np
import torch
from torch import nn
from src.frozen_view_head import FrozenViewHead

COLUMNS = ['log_faces', 'adjacent_normal_cos_std', 'boundary_edge_ratio', 'log_components']

def fit_targets(raw, train_indices):
    raw=np.asarray(raw,dtype=np.float64).copy()
    raw[~np.isfinite(raw)]=np.nan
    median=np.nanmedian(raw[train_indices],axis=0)
    if not np.isfinite(median).all():raise ValueError('All-missing training target')
    filled=np.where(np.isfinite(raw),raw,median)
    mean=filled[train_indices].mean(0);std=filled[train_indices].std(0).clip(1e-6)
    return ((filled-mean)/std).clip(-5,5).astype(np.float32), {'median':median,'mean':mean,'std':std}

class VisualGeometryAux(FrozenViewHead):
    def __init__(self,image_dim=2304,geometry_dim=408):
        super().__init__(image_dim,geometry_dim)
        with torch.random.fork_rng(devices=[]):self.aux_head=nn.Linear(256,4)
    def forward(self,views,geometry,return_aux=False):
        primary=super().forward(views,geometry)
        if not return_aux:return primary
        return primary,self.aux_head(self.project(views).mean(1))
