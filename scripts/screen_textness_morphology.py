"""Fixed cached-head test of render morphology proxies, not an OCR system."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def mask_features(mask):
    """Stroke/line/component morphology absent from existing occupancy statistics."""
    area = max(int(mask.sum()), 1)
    distance = ndi.distance_transform_edt(mask)
    ridges = mask & (distance >= ndi.maximum_filter(distance, size=3))
    widths = distance[ridges] * 2
    stroke_mean = float(widths.mean()) if len(widths) else 0.
    stroke_cv = float(widths.std() / max(stroke_mean, 1e-6)) if len(widths) else 0.
    horizontal = ndi.binary_opening(mask, structure=np.ones((1, 9)))
    vertical = ndi.binary_opening(mask, structure=np.ones((9, 1)))
    components, count = ndi.label(mask)
    boxes = ndi.find_objects(components)
    sizes = np.bincount(components.ravel())[1:]
    descriptors = []
    for index, box in enumerate(boxes):
        if box is None or sizes[index] < 4:
            continue
        height, width = [v.stop - v.start for v in box]
        descriptors.append([height, width, sizes[index], (box[0].start + box[0].stop) / 2,
                            (box[1].start + box[1].stop) / 2])
    if descriptors:
        d = np.asarray(descriptors, dtype=float)
        ratio = d[:, 1] / d[:, 0]
        characters = (ratio > .15) & (ratio < 2) & (d[:, 0] >= 4) & (d[:, 0] <= 48)
        square = (ratio > .75) & (ratio < 1.33)
        tall = ratio < .3
        # Pairwise repeated component heights and horizontal baseline alignment.
        pairs = np.triu(np.ones((len(d), len(d)), dtype=bool), 1)
        height_ratio = np.minimum(d[:, None, 0], d[None, :, 0]) / np.maximum(d[:, None, 0], d[None, :, 0])
        aligned = (np.abs(d[:, None, 3] - d[None, :, 3]) < .3 * np.maximum(d[:, None, 0], d[None, :, 0])) & (height_ratio > .7)
        repeated = float(((height_ratio > .85) & pairs).sum() / max(pairs.sum(), 1))
        alignment = float((aligned & pairs).sum() / max(pairs.sum(), 1))
        extra = [np.log1p(characters.sum()), d[characters, 2].sum() / area,
                 d[square, 2].sum() / area, d[tall, 2].sum() / area, repeated, alignment]
    else:
        extra = [0.] * 6
    return np.asarray([stroke_mean / 96, stroke_cv, (widths <= 4).mean() if len(widths) else 0.,
                       ridges.sum() / area, horizontal.sum() / area, vertical.sum() / area,
                       (horizontal & vertical).sum() / area, *extra], dtype=np.float32)


def render_features(path):
    with Image.open(path) as source:
        source = source.convert('RGB')
        width, height = source.size
        columns, rows = (3, 2) if width >= height else (2, 3)
        features = []
        for row in range(rows):
            for column in range(columns):
                image = source.crop((round(column * width / columns), round(row * height / rows),
                                     round((column + 1) * width / columns), round((row + 1) * height / rows)))
                rgb = np.asarray(image.resize((96, 96), Image.Resampling.BILINEAR))
                features.append(mask_features(rgb.min(2) < 245))
    values = np.stack(features)
    return np.concatenate([values.mean(0), values.std(0), values.min(0), values.max(0)])


class MorphologyHead(FrozenViewHead):
    def __init__(self, image_dim, geometry_dim, feature_dim):
        super().__init__(image_dim, geometry_dim)
        with torch.random.fork_rng(devices=[]):
            self.morphology = nn.Sequential(nn.Linear(feature_dim, 32), nn.GELU(), nn.Linear(32, 11))
            nn.init.zeros_(self.morphology[-1].weight)
            nn.init.zeros_(self.morphology[-1].bias)

    def forward(self, views, geometry, morphology):
        return super().forward(views, geometry) + self.morphology(morphology)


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
    config = {'arms': ['zero', 'morphology'], 'seeds': [42, 43], 'epochs': 8, 'batch': 64,
              'learning_rate': .0005, 'weight_decay': .01, 'threads': 2, 'device': 'cpu',
              'train': 1553, 'calibration': 500, 'screen': 1021, 'resize': 96,
              'feature_count': 52, 'advance': 'mean score delta >= .15 and positive both seeds; quality AP nondecreasing both',
              'selection': 'fixed final epoch; no screen selection; all 11 output logits may change',
              'source_hashes': {str(p): digest(p) for p in [Path(__file__), Path('src/frozen_view_head.py'), Path('src/metrics.py')]},
              'split_manifest_sha256': digest('reports/single19_metric_rank_control/manifest.json')}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    feature_list = []
    for index, item in enumerate(ids):
        feature_list.append(render_features(Path('data/AIC_data/train') / f'{item}.png'))
        if (index + 1) % 500 == 0:
            print(json.dumps({'extracted': index + 1, 'seconds': time.monotonic() - started}), flush=True)
    raw = np.stack(feature_list)
    assert raw.shape == (3074, 52) and np.isfinite(raw).all()
    mean, std = raw[train].mean(0), np.maximum(raw[train].std(0), 1e-5)
    features = np.clip((raw - mean) / std, -8, 8).astype(np.float32)
    np.savez_compressed(output / 'features.npz', ids=ids, raw=raw, mean=mean, std=std)
    y_train = torch.from_numpy(labels[train])
    positives = y_train.sum(0)
    positive_weight = ((len(train) - positives) / positives.clamp_min(1)).sqrt().clamp(.75, 6)
    label_weight = metric_label_weights(y_train)
    results = []
    binaries = {}
    for seed in config['seeds']:
        for arm in config['arms']:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = MorphologyHead(2304, geometry.shape[1], 52)
            initial_hash = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            auxiliary = features if arm == 'morphology' else np.zeros_like(features)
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
                    logits = model(x, g, f)
                    loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=positive_weight,
                                                                          reduction='none') * label_weight).sum(1).mean()
                    assert torch.isfinite(loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                    epoch_loss.append(float(loss.detach()))
                scheduler.step()
                losses.append(float(np.mean(epoch_loss)))
            model.eval()
            with torch.inference_mode():
                probabilities = np.concatenate([model(torch.from_numpy(views[ix]), torch.from_numpy(geometry[ix]),
                                                       torch.from_numpy(auxiliary[ix])).sigmoid().numpy()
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
        assert lookup['zero', seed]['initial_sha256'] == lookup['morphology', seed]['initial_sha256']
    deltas = [lookup['morphology', seed]['metrics']['score'] - lookup['zero', seed]['metrics']['score'] for seed in config['seeds']]
    ap_deltas = [lookup['morphology', seed]['ap']['OUTPUT:quality'] - lookup['zero', seed]['ap']['OUTPUT:quality'] for seed in config['seeds']]
    decision = {'seed_deltas': deltas, 'mean_delta': float(np.mean(deltas)), 'quality_ap_deltas': ap_deltas,
                'advance': bool(np.mean(deltas) >= .15 and min(deltas) > 0 and min(ap_deltas) >= 0),
                'seconds': time.monotonic() - started,
                'limitation': 'Reused development screen; textness is morphology proxy, no OCR/transcription or semantic prompts tested.'}
    (output / 'decision.json').write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision), flush=True)


if __name__ == '__main__':
    main()
