"""Project cached CLIP CLS vectors, verify head compatibility, score six views."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pretrained_policy import PINNED_REVISIONS


def aesthetic_features(cls, projection, weight, bias):
    if cls.ndim != 3 or cls.shape[1:] != (6, 1024):
        raise ValueError('Expected six 1024-dimensional CLIP CLS vectors')
    if projection.shape != (1024, 768) or weight.shape != (1, 768):
        raise ValueError('Wrong CLIP projection or aesthetic head')
    embedding = cls @ projection
    norms = np.linalg.norm(embedding, axis=-1, keepdims=True)
    if not np.isfinite(embedding).all() or np.any(norms < 1e-10):
        raise ValueError('Invalid projected embeddings')
    scores = ((embedding / norms) @ weight.T + bias)[..., 0]
    return np.column_stack([scores, scores.mean(1), scores.min(1),
                            scores.max(1), scores.std(1)]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    cache, out = Path(args.cache), Path(args.output)
    if out.exists():
        raise FileExistsError('Fresh output required')
    name = 'vit_large_patch14_clip_224.openai'
    config = json.loads((cache / 'config.json').read_text())
    if config['backbone'] != name or config['weight_revision'] != PINNED_REVISIONS[name]:
        raise ValueError('Wrong backbone or revision')
    values = np.load(cache / 'train.npy', mmap_mode='r')
    ids = pd.read_csv(cache / 'train_ids.csv', dtype=str).item_id
    meta = json.loads((cache / 'train_complete.json').read_text())
    if (not ids.is_unique or meta['rows'] != len(ids) or
            list(values.shape) != meta['shape'] or values.shape != (len(ids), 6, 2048)):
        raise ValueError('Incomplete or incompatible cache')
    path = hf_hub_download('timm/' + name, 'pytorch_model.bin',
                           revision=PINNED_REVISIONS[name], local_files_only=True)
    state = torch.load(path, weights_only=True, map_location='cpu')
    projection = state['visual.proj'].float()
    head_path = Path('data/pretrained/aesthetic/sa_0_4_vit_l_14_linear.pth')
    digest = hashlib.sha256(head_path.read_bytes()).hexdigest()
    if digest != '2cd4e60f4f24ae3bcd57b847b13c1f3ba27edc28cc1a7f9ce74ee9f421243cba':
        raise ValueError('Aesthetic head checksum mismatch')
    head = torch.load(head_path, weights_only=True, map_location='cpu')
    # Verify cached representation convention against timm's complete visual
    # forward, including the pretrained projection. No labels are used.
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = timm.create_model(name, pretrained=True, num_classes=768,
        pretrained_cfg_overlay={'hf_hub_id': 'timm/' + name + '@' + PINNED_REVISIONS[name]}).eval()
    with torch.inference_mode():
        x = torch.randn(1, 3, 224, 224)
        cls = model.forward_features(x)[:, 0]
        direct = model(x)
        torch.testing.assert_close(cls @ projection, direct, atol=1e-5, rtol=1e-5)
        error = float((cls @ projection - direct).abs().max())
    features = aesthetic_features(np.asarray(values[:, :, :1024], dtype=np.float32),
        projection.numpy(), head['weight'].numpy(), head['bias'].numpy())
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite aesthetic scores')
    out.mkdir(parents=True)
    np.savez_compressed(out / 'features.npz', ids=ids.to_numpy(dtype=str), features=features)
    (out / 'complete.json').write_text(json.dumps({'rows':len(ids), 'shape':list(features.shape),
        'source_cache':str(cache), 'labels_used':False, 'head_sha256':digest,
        'projection_max_error':error, 'clip_revision':PINNED_REVISIONS[name],
        'columns':['view0','view1','view2','view3','view4','view5','mean','min','max','std']}, indent=2))
    print('COMPLETE', features.shape, 'projection_error', error, flush=True)


if __name__ == '__main__':
    main()
