"""Matched frozen SigLIP plus pretrained raw3D TRELLIS latent head screen."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset
from src.config import TARGET_COLUMNS
from src.frozen_view_head import FrozenViewHead, metric_label_weights
from src.metrics import competition_score, optimize_quality_blend, enforce_quality_consistency


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class MorphologyHead(FrozenViewHead):
    def __init__(self, image_dim, geometry_dim, feature_dim):
        super().__init__(image_dim, geometry_dim+128)
        self.spatial=nn.Sequential(nn.Conv3d(8,16,3,stride=2,padding=1),nn.GELU(),
            nn.Conv3d(16,32,3,stride=2,padding=1),nn.GELU(),nn.Flatten(),
            nn.LayerNorm(32*4*4*4),nn.Linear(32*4*4*4,128),nn.GELU())
    def forward(self, views, geometry, morphology):
        return super().forward(views, torch.cat([geometry,self.spatial(morphology)],1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--models', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    output, models = Path(args.output), Path(args.models)
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    assert not (output / 'results.json').exists()
    started = time.monotonic()
    package = Path('reports/single19_sam_package')
    data = np.load(package / 'data.npz')
    ids, geometry, labels = data['ids'], data['g'], data['y']
    manifest = json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text())
    assert ids.tolist() == sum([manifest['parts'][key]['ids'] for key in ('train', 'calibration', 'screen')], [])
    train, calibration, screen = np.arange(1553), np.arange(1553, 2053), np.arange(2053, 3074)
    assert len(set(ids)) == 3074
    assert np.all(data['folds'][train] == 2) and np.all(data['folds'][calibration] == 1) and np.all(data['folds'][screen] == 1)
    cache = Path('data/siglip2_so400m384')
    positions = pd.Index(pd.read_csv(cache / 'train_ids.csv').item_id).get_indexer(ids)
    assert positions.min() >= 0
    views = np.array(np.load(cache / 'train.npy', mmap_mode='r')[positions], dtype=np.float32)
    assert views.shape == (3074, 6, 2304)
    config = {'arms': ['zero', 'trellis'], 'seeds': [42, 43], 'epochs': 8, 'batch': 64,
              'learning_rate': .0005, 'weight_decay': .01, 'threads': 2, 'device': 'cuda',
              'train': 1553, 'calibration': 500, 'screen': 1021, 'latent_pool_resolution': 4,
              'feature_shape': [8,16,16,16], 'advance': 'report all deltas; no preset arbitrary magnitude gate',
              'selection': 'fixed final epoch; no screen selection; all 11 output logits may change',
              'source_hashes': {str(p): digest(p) for p in [Path(__file__), Path('src/frozen_view_head.py'), Path('src/metrics.py')]},
              'split_manifest_sha256': digest('reports/single19_metric_rank_control/manifest.json')}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    cache3d=Path('data/trellis_latent_screen_r01')
    assert (cache3d/'complete.json').exists()
    source_ids=pd.read_csv(cache3d/'ids.csv').item_id
    order=pd.Index(source_ids).get_indexer(ids);assert order.min()>=0
    raw=np.array(np.load(cache3d/'latent.npy',mmap_mode='r')[order],dtype=np.float32)
    assert raw.shape==(3074,8,16,16,16) and np.isfinite(raw).all()
    mean, std = raw[train].mean((0,2,3,4),keepdims=True), np.maximum(raw[train].std((0,2,3,4),keepdims=True), 1e-5)
    features = np.clip((raw - mean) / std, -8, 8).astype(np.float32)
    np.savez_compressed(output / 'features.npz', ids=ids, mean=mean, std=std)
    y_train = torch.from_numpy(labels[train])
    positives = y_train.sum(0)
    positive_weight = ((len(train) - positives) / positives.clamp_min(1)).sqrt().clamp(.75, 6)
    label_weight = metric_label_weights(y_train).cuda()
    positive_weight=positive_weight.cuda()
    results = []
    binaries = {}
    for seed in config['seeds']:
        for arm in config['arms']:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = MorphologyHead(2304, geometry.shape[1], 536)
            initial_hash = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            model=model.cuda()
            auxiliary = features if arm == 'trellis' else np.zeros_like(features)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
            loader = DataLoader(TensorDataset(torch.from_numpy(views[train]), torch.from_numpy(geometry[train]),
                                             torch.from_numpy(auxiliary[train]), y_train), batch_size=64,
                                shuffle=True, generator=torch.Generator().manual_seed(seed))
            losses = []
            for epoch in range(8):
                model.train()
                epoch_loss = []
                for x, g, f, y in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x.cuda(), g.cuda(), f.cuda())
                    y=y.cuda()
                    loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=positive_weight,
                                                                          reduction='none') * label_weight).sum(1).mean()
                    assert torch.isfinite(loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                    epoch_loss.append(float(loss.detach()))
                scheduler.step()
                losses.append(float(np.mean(epoch_loss)))
                print(json.dumps({'arm':arm,'seed':seed,'epoch':epoch+1,'loss':losses[-1]}),flush=True)
            model.eval()
            with torch.inference_mode():
                probabilities = np.concatenate([model(torch.from_numpy(views[ix]).cuda(), torch.from_numpy(geometry[ix]).cuda(),
                                                       torch.from_numpy(auxiliary[ix]).cuda()).sigmoid().cpu().numpy()
                                                for ix in np.array_split(np.r_[calibration, screen], 25)])
            alpha, rule, thresholds, _ = optimize_quality_blend(labels[calibration], probabilities[:500])
            binary = enforce_quality_consistency(probabilities[500:], alpha, rule) >= thresholds
            binaries[arm, seed] = binary
            metrics = competition_score(labels[screen], binary)
            ap = {name: float(average_precision_score(labels[screen, j], probabilities[500:, j]))
                  for j, name in enumerate(TARGET_COLUMNS)}
            row = {'arm': arm, 'seed': seed, 'metrics': metrics, 'ap': ap, 'initial_sha256': initial_hash,
                   'train_loss': losses}
            results.append(row)
            np.savez_compressed(output / f'{arm}_{seed}.npz', ids=ids[1553:], labels=labels[1553:],
                                probabilities=probabilities, alpha=alpha, rule=rule, thresholds=thresholds)
            torch.save({'model': model.state_dict(), 'feature_mean': mean, 'feature_std': std,
                        'alpha': alpha, 'rule': rule, 'thresholds': thresholds, 'seed': seed,
                        'geometry_source': 'reports/single19_sam_package/data.npz'}, models / f'{arm}_{seed}.pt')
            (output / 'results.json').write_text(json.dumps(results, indent=2))
            print(json.dumps({'arm': arm, 'seed': seed, 'metrics': metrics, 'seconds': time.monotonic() - started}), flush=True)
    lookup = {(r['arm'], r['seed']): r for r in results}
    for seed in config['seeds']:
        assert lookup['zero', seed]['initial_sha256'] == lookup['trellis', seed]['initial_sha256']
    deltas = [lookup['trellis', seed]['metrics']['score'] - lookup['zero', seed]['metrics']['score'] for seed in config['seeds']]
    ap_deltas = [lookup['trellis', seed]['ap']['OUTPUT:quality'] - lookup['zero', seed]['ap']['OUTPUT:quality'] for seed in config['seeds']]
    decision = {'seed_deltas': deltas, 'mean_delta': float(np.mean(deltas)), 'quality_ap_deltas': ap_deltas,
                'advance': bool(np.mean(deltas) > 0 and min(deltas) > 0),
                'seconds': time.monotonic() - started,
                'limitation': 'Reused development screen, raw8x16cubed spatial3DCNN branch to128embedding with visual/geometry jointhead; matchedzerolatent controls. No fold0 or LB tested.'}
    (output / 'decision.json').write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision), flush=True)


if __name__ == '__main__':
    main()
