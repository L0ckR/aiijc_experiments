"""Controlled reflection-only ablation of the legacy MultiViewNet pipeline."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['HF_HUB_OFFLINE'] = '1'
import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from PIL import Image
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import MultiViewNet
from src.data import split_six_views, IMAGENET_MEAN, IMAGENET_STD, flip_normalized_normal_maps
from src.block_calibration_v2 import fit_block_calibration_v2, apply_block_calibration_v2
from src.config import TARGET_COLUMNS
from src.metrics import competition_score
from sklearn.metrics import average_precision_score, f1_score

MODES = ('none', 'legacy', 'foreground')

def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def reflection_coin(seed, epoch, row, view):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, row, view])).random() < .5

def reflect_pixels(x, mode):
    if mode == 'none':
        return x
    y = x.flip(-1).clone()
    if mode == 'legacy':
        y[0] = 255 - y[0]
    elif mode == 'foreground':
        y[0] = torch.where((y < 245).any(0), 255 - y[0], y[0])
    else:
        raise ValueError(mode)
    return y

class Images(Dataset):
    def __init__(self, indices, ids, geometry, labels, root, mode, seed, epoch):
        self.indices, self.ids, self.geometry, self.labels = indices, ids, geometry, labels
        self.root, self.mode, self.seed, self.epoch = Path(root), mode, seed, epoch
        self.resize = v2.Resize((224, 224), antialias=True)
        self.normalize = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        row = int(self.indices[index])
        with Image.open(self.root / (self.ids[row] + '.png')) as source:
            views = []
            for view, image in enumerate(split_six_views(source.convert('RGB'))):
                pixels = self.resize(v2.ToImage()(image))
                if reflection_coin(self.seed, self.epoch, row, view):
                    pixels = reflect_pixels(pixels, self.mode)
                views.append(self.normalize(pixels.float() / 255))
        return torch.stack(views), torch.from_numpy(self.geometry[row]), torch.from_numpy(self.labels[row])

def main(config_path):
    config = json.loads(Path(config_path).read_text())
    out = Path(config['output']); out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'results.json').exists()
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + '\n')
    for path, digest in config['source_hashes'].items():
        assert sha(path) == digest, path
    assert config['epochs'] == 3 and config['size'] == 224
    assert config['seeds'] == [43] and config['training_modes'] == ['legacy', 'foreground']
    assert sha(config['weight_path']) == config['weight_sha256']
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > config['deadline_seconds']:
            raise TimeoutError('Declared runtime deadline exceeded')
    torch.set_num_threads(2)
    manifest = json.loads(Path(config['manifest']).read_text())
    ids = np.asarray(sum([manifest['parts'][part]['ids'] for part in ('train', 'calibration', 'screen')], []))
    assert len(set(ids)) == 3074
    train = np.arange(16 if config['smoke_only'] else 1553)
    evaluation = train if config['smoke_only'] else np.arange(1553, 3074)
    canonical = pd.read_csv(config['labels'], dtype={'item_id': str}).set_index('item_id')
    assert canonical.index.is_unique
    labels = canonical.loc[ids, TARGET_COLUMNS].to_numpy(np.float32)
    raw = pd.read_csv(config['geometry'], dtype={'item_id': str}).set_index('item_id')
    assert raw.index.is_unique
    names = [name for name in raw.columns if name != 'feature_error']
    values = raw.loc[ids, names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float64)
    # Resource fit uses only its16 train rows; full recipe fits1553 only.
    median = np.nanmedian(values[train], axis=0)
    median = np.nan_to_num(median, nan=0)
    values = np.where(np.isfinite(values), values, median)
    mean, std = values[train].mean(0), values[train].std(0).clip(1e-6)
    geometry = ((values-mean)/std).astype(np.float32)
    assert np.isfinite(geometry).all()
    save('geometry_scaler.json', {'columns': names, 'median': median.tolist(), 'mean': mean.tolist(), 'std': std.tolist(), 'training_ids': ids[train].tolist()})
    assert all((Path(config['image_root']) / (item + '.png')).is_file() for item in ids[np.r_[train, evaluation]])
    def loader(indices, mode, seed, epoch, batch):
        return DataLoader(Images(indices, ids, geometry, labels, config['image_root'], mode, seed, epoch),
                          batch_size=batch, shuffle=False, num_workers=2, pin_memory=True,
                          generator=torch.Generator().manual_seed(seed))
    pretrained = load_file(config['weight_path'])
    # ImageNet classification layer is deliberately absent from num_classes=0 backbone.
    removed = [key for key in pretrained if key.startswith('head.fc.')]
    assert set(removed) == {'head.fc.weight', 'head.fc.bias'}
    pretrained = {key: value for key, value in pretrained.items() if key not in removed}
    torch.cuda.set_per_process_memory_fraction(.65)
    results = []
    for seed in config['seeds']:
        for mode in config['training_modes']:
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            model = MultiViewNet(geometry.shape[1], 11, backbone=config['backbone'], pretrained=False)
            model.backbone.load_state_dict(pretrained, strict=True)
            # Every mode has exactly the same pretrained backbone + random task head.
            initial_hash = hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
            model.cuda(); torch.cuda.reset_peak_memory_stats()
            optimizer = torch.optim.AdamW([
                {'params': model.backbone.parameters(), 'lr': .00006},
                {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')], 'lr': .0003}], weight_decay=.0002)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3)
            positive = labels[train].sum(0)
            weight = torch.tensor(np.sqrt((len(train)-positive) / np.maximum(positive, 1)).clip(.75, 6), device='cuda')
            history, orders = [], []
            train_started = time.monotonic()
            for epoch in range(1 if config['smoke_only'] else 3):
                model.train()
                order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(seed+epoch)).numpy()]
                orders.append(ids[order].tolist())
                for step, (images, geom, target) in enumerate(loader(order, mode, seed, epoch, config['batch_size'])):
                    deadline(); optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(images.cuda(), geom.cuda())
                        loss = nn.functional.binary_cross_entropy_with_logits(logits, target.cuda(), pos_weight=weight)
                    assert torch.isfinite(loss)
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True); optimizer.step()
                    history.append(float(loss.detach()))
                    if step % 32 == 0:
                        print(json.dumps({'seed': seed, 'mode': mode, 'epoch': epoch, 'step': step, 'elapsed': time.monotonic()-started}), flush=True)
                scheduler.step()
            train_seconds = time.monotonic()-train_started
            model.eval(); probabilities = {tta: [] for tta in MODES}; infer_started = time.monotonic()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for step, (images, geom, _) in enumerate(loader(evaluation, 'none', seed, 0, config['eval_batch_size'])):
                    deadline(); images, geom = images.cuda(), geom.cuda()
                    base = model(images, geom).float()
                    probabilities['none'].append(base.sigmoid().cpu().numpy())
                    for tta in ('legacy', 'foreground'):
                        reflected = model(flip_normalized_normal_maps(images, tta), geom).float()
                        probabilities[tta].append(((base+reflected)/2).sigmoid().cpu().numpy())
                    if step % 32 == 0:
                        print(json.dumps({'inference': mode, 'seed': seed, 'rows': step*config['eval_batch_size'], 'elapsed': time.monotonic()-started}), flush=True)
            probability = {tta: np.concatenate(rows) for tta, rows in probabilities.items()}
            assert all(np.isfinite(p).all() for p in probability.values())
            record = {'seed': seed, 'training_mode': mode, 'initial_state_sha256': initial_hash,
                      'training_seconds': train_seconds, 'three_tta_seconds': time.monotonic()-infer_started,
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'mean_loss': float(np.mean(history))}
            save(f'orders_{mode}_{seed}.json', {'epochs': orders})
            if not config['smoke_only']:
                models = Path(config['models']); models.mkdir(parents=True, exist_ok=True)
                torch.save({'model': model.cpu().state_dict(), 'seed': seed, 'normal_flip_mode': mode,
                            'config': config, 'training_ids': ids[train].tolist()}, models/f'{mode}_{seed}.pt')
                for tta, p in probability.items():
                    recipe = fit_block_calibration_v2(labels[1553:2053], p[:500], p[:500, :10])
                    binary = apply_block_calibration_v2(p[500:], p[500:, :10], recipe)
                    results.append({**record, 'tta_mode': tta, 'calibration': recipe,
                                    'metrics': competition_score(labels[2053:], binary),
                                    'AP': dict(zip(TARGET_COLUMNS, map(float, average_precision_score(labels[2053:], p[500:], average=None)))),
                                    'F1': dict(zip(TARGET_COLUMNS, map(float, f1_score(labels[2053:], binary, average=None, zero_division=0))))})
                    np.savez_compressed(out/f'{mode}_{tta}_{seed}.npz', item_id=ids[1553:], probabilities=p, screen_binary=binary)
            else:
                results.append(record)
            save('progress.json', {'runs': results, 'elapsed': time.monotonic()-started})
            del model, optimizer, scheduler
            torch.cuda.empty_cache()
    for seed in config['seeds']:
        assert len({r['initial_state_sha256'] for r in results if r['seed'] == seed}) == 1
    for path, digest in config['source_hashes'].items():
        assert sha(path) == digest, path
    save('results.json', {'status': 'completed', 'resource_only': config['smoke_only'], 'runs': results,
                          'elapsed': time.monotonic()-started, 'source_hashes': config['source_hashes'],
                          'config_sha256': sha(config_path), 'torch': torch.__version__,
                          'note': 'Same legacy architecture and preprocessing. Train-only raw geometry imputation and reused development split differ from historical original run; seeds are not independent datasets.'})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--config', required=True); args = parser.parse_args()
    try:
        main(args.config)
    except Exception as error:
        out = Path(json.loads(Path(args.config).read_text())['output']); out.mkdir(parents=True, exist_ok=True)
        (out/'failure.json').write_text(json.dumps({'error': str(error), 'traceback': traceback.format_exc()}, indent=2))
        raise
