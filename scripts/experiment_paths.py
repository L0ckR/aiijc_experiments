"""Explicit compatibility mapping for historical root model aliases.

New runs should pass an `experiments/<family>/models/<run_id>` path directly.
This module only lets maintained local entrypoints read the historical aliases
after the root symlinks are removed.  It intentionally does not patch pathlib,
change the working directory, or support Colab/dist payloads.
"""
from __future__ import annotations

from pathlib import Path


LEGACY_MODEL_ROOTS = {
    'models': 'experiments/baseline_and_other/models/models',
    'models_base_no_stat_control_smoke': 'experiments/tabular/models/models_base_no_stat_control_smoke',
    'models_base_stat_fusion': 'experiments/tabular/models/models_base_stat_fusion',
    'models_base_stat_fusion_smoke': 'experiments/tabular/models/models_base_stat_fusion_smoke',
    'models_cat2': 'experiments/tabular/models/models_cat2',
    'models_clip_shaded12_finetune': 'experiments/clip/models/models_clip_shaded12_finetune',
    'models_clip_shaded12_smoke': 'experiments/clip/models/models_clip_shaded12_smoke',
    'models_clip_shaded_bce': 'experiments/clip/models/models_clip_shaded_bce',
    'models_clip_shaded_finetune': 'experiments/clip/models/models_clip_shaded_finetune',
    'models_clip_shaded_gradient_smoke': 'experiments/clip/models/models_clip_shaded_gradient_smoke',
    'models_dgcnn_finetune_gate': 'experiments/geometry/models/models_dgcnn_finetune_gate',
    'models_dinov2_allblocks': 'experiments/dino/models/models_dinov2_allblocks',
    'models_dinov2_allblocks_smoke': 'experiments/dino/models/models_dinov2_allblocks_smoke',
    'models_dinov2_b336_linear': 'experiments/dino/models/models_dinov2_b336_linear',
    'models_dinov2_b518_bce': 'experiments/dino/models/models_dinov2_b518_bce',
    'models_dinov2_b518_linear': 'experiments/dino/models/models_dinov2_b518_linear',
    'models_dinov2_finetune': 'experiments/dino/models/models_dinov2_finetune',
    'models_dinov2_finetune_smoke': 'experiments/dino/models/models_dinov2_finetune_smoke',
    'models_dinov2_finetune_update_smoke': 'experiments/dino/models/models_dinov2_finetune_update_smoke',
    'models_dinov2_geonorm_bce': 'experiments/dino/models/models_dinov2_geonorm_bce',
    'models_dinov2_geonorm_control': 'experiments/dino/models/models_dinov2_geonorm_control',
    'models_dinov2_local_bce': 'experiments/dino/models/models_dinov2_local_bce',
    'models_dinov2_stat_bce': 'experiments/dino/models/models_dinov2_stat_bce',
    'models_dinov2_stat_metric': 'experiments/dino/models/models_dinov2_stat_metric',
    'models_dinov3_bce': 'experiments/dino/models/models_dinov3_bce',
    'models_dinov3_finetune': 'experiments/dino/models/models_dinov3_finetune',
    'models_dinov3_finetune_smoke': 'experiments/dino/models/models_dinov3_finetune_smoke',
    'models_effnet': 'experiments/image_backbones/models/models_effnet',
    'models_geometry_logloss': 'experiments/geometry/models/models_geometry_logloss',
    'models_meshnet_gate': 'experiments/geometry/models/models_meshnet_gate',
    'models_runA': 'experiments/baseline_and_other/models/models_runA',
    'models_runB': 'experiments/ensembles/models/models_runB',
    'models_siglip2_bce_fold1_v1': 'experiments/siglip/models/models_siglip2_bce_fold1_v1',
    'models_siglip2_finetune': 'experiments/siglip/models/models_siglip2_finetune',
    'models_siglip2_finetune_smoke': 'experiments/siglip/models/models_siglip2_finetune_smoke',
    'models_siglip2_fullblocks': 'experiments/siglip/models/models_siglip2_fullblocks',
    'models_siglip2_fullblocks_smoke': 'experiments/siglip/models/models_siglip2_fullblocks_smoke',
    'models_siglip2_metric_finetune_v1': 'experiments/siglip/models/models_siglip2_metric_finetune_v1',
    'models_siglip2_metric_smoke_v1': 'experiments/siglip/models/models_siglip2_metric_smoke_v1',
    'models_siglip2_metric_smoke_v2': 'experiments/siglip/models/models_siglip2_metric_smoke_v2',
    'models_siglip2_metric_smoke_v3': 'experiments/siglip/models/models_siglip2_metric_smoke_v3',
    'models_siglip2_rank_head_v1': 'experiments/siglip/models/models_siglip2_rank_head_v1',
    'models_siglip2_so400m_bce': 'experiments/siglip/models/models_siglip2_so400m_bce',
    'models_stacking': 'experiments/ensembles/models/models_stacking',
    'models_stat_v1': 'experiments/tabular/models/models_stat_v1',
    'models_topology': 'experiments/geometry/models/models_topology',
    'models_topology_logloss': 'experiments/geometry/models/models_topology_logloss',
    'models_v8': 'experiments/baseline_and_other/models/models_v8',
}


def model_path(path: str | Path) -> Path:
    """Map an explicit legacy alias's first segment; preserve real new paths."""
    value = Path(path)
    if value.is_absolute() or not value.parts:
        return value
    replacement = LEGACY_MODEL_ROOTS.get(value.parts[0])
    return Path(replacement, *value.parts[1:]) if replacement else value


def model_default(alias: str) -> str:
    """Return a real, project-relative path suitable for argparse defaults."""
    return str(model_path(alias))
