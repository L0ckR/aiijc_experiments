"""Frozen DINO component descriptors, with identical whole-view control metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
import timm
import torch

from scripts.finetune_dinov2_v2 import cache_transform
from scripts.nested_seven_gpu_producer_v2 import load_external
from scripts.probe_component_embeddings import matched_tokens
from src.precision_contract import apply_precision_contract, training_precision_contract


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_render(path, item, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError('Render SHA mismatch: ' + item)
    with np.load(path, allow_pickle=False) as value:
        data = {key: value[key].copy() for key in value.files}
    if data['item_id'].item() != item:
        raise ValueError('Render ID mismatch')
    for key, shape in [('whole_gray', (6, 224, 224)), ('whole_mask', (6, 224, 224)),
                       ('group_gray', (9, 6, 224, 224)), ('group_mask', (9, 6, 224, 224))]:
        if data[key].shape != shape or data[key].dtype != np.uint8:
            raise ValueError('Render schema: ' + key)
    for key in ('whole_mask', 'group_mask', 'slot_valid', 'group_available', 'group_visible', 'object_available'):
        if not np.isin(data[key], [0, 1]).all():
            raise ValueError('Nonbinary availability: ' + key)
    valid = data['slot_valid'].astype(bool)
    if valid.shape != (9,) or not np.array_equal(valid, data['group_available'].astype(bool)):
        raise ValueError('Geometric availability disagreement')
    if not np.array_equal(data['group_visible'].astype(bool), data['group_mask'].any((2, 3))):
        raise ValueError('View visibility disagreement')
    if data['group_mask'][~valid].any() or data['group_gray'][~valid].any():
        raise ValueError('Padded groups contain pixels')
    for key, shape in [('slot_centroid', (9, 3)), ('slot_size', (9, 3)), ('slot_area_fraction', (9,))]:
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError('Relation schema: ' + key)
    if not data['object_available'].item() and (valid.any() or data['whole_mask'].any()):
        raise ValueError('Unavailable geometry contains foreground')
    return data


def component_descriptors(data, organizer, encode):
    """Whole views always encode; invisible component views never enter pooling."""
    whole = encode(np.repeat(data['whole_gray'][..., None], 3, axis=-1))
    occupancy = data['group_mask'].mean((2, 3), dtype=np.float64)
    groups = np.zeros((9, 6, 1536), np.float32)
    for group in range(9):
        visible = occupancy[group] > 0
        if visible.any():
            rgb = np.repeat(data['group_gray'][group, visible, ..., None], 3, axis=-1)
            groups[group, visible] = encode(rgb)
    control, candidate, weights, visual_valid = matched_tokens(
        whole, groups, occupancy, data['slot_valid'])
    result = {
        'organizer_features': np.asarray(organizer, np.float16),
        'whole_features': whole.astype(np.float16),
        'group_view_features': groups.astype(np.float16),
        'control_tokens': control, 'candidate_tokens': candidate,
        'visibility_weight': weights, 'occupancy': occupancy.astype(np.float32),
        'visual_valid': visual_valid,
        **{key: data[key].copy() for key in ('slot_centroid', 'slot_size', 'slot_area_fraction', 'slot_valid')},
        'object_available': data['object_available'].copy(),
    }
    if result['organizer_features'].shape != (6, 1536):
        raise ValueError('Organizer cache schema')
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite descriptor')
    return result


def run(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError('Fresh output required')
    for path, expected in config['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input pin mismatch: ' + path)
    render_config = json.loads(Path(config['render_config']).read_text())
    render_root = Path(render_config['output'])
    complete_path = render_root / 'complete.json'
    sha_from_start = sha(complete_path)
    complete = json.loads(complete_path.read_text())
    ids = config['ids']
    if (complete['status'] != 'completed' or complete['unexpected_failures'] != 0
            or complete['labels_read'] is not False or len(ids) != 3074
            or ids != render_config['ids'] or len(set(ids)) != len(ids)
            or [row['item_id'] for row in complete['records']] != ids
            or complete['source_sha256'] != sha(config['render_runner'])
            or complete['input_sha256'] != render_config['input_sha256']):
        raise ValueError('Full render lineage/coverage mismatch')
    records_by_id = {row['item_id']: row for row in complete['records']}
    cache_ids = pd.read_csv(Path(config['cache']) / 'train_ids.csv', dtype=str).item_id.tolist()
    if len(cache_ids) != len(set(cache_ids)):
        raise ValueError('Duplicate organizer cache IDs')
    positions = {item: i for i, item in enumerate(cache_ids)}
    cached = np.load(Path(config['cache']) / 'train.npy', mmap_mode='r')
    if cached.shape != (len(cache_ids), 6, 1536) or cached.dtype != np.float16:
        raise ValueError('Original organizer cache schema')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    apply_precision_contract(training_precision_contract())
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    model = timm.create_model(config['recipe']['backbone'], pretrained=False, num_classes=0, img_size=336)
    load_external(model, config['recipe'])
    model = model.cuda().eval().requires_grad_(False)
    assert model.num_prefix_tokens == 1 and model.num_features == 768
    transform = cache_transform(json.loads(Path(config['cache_config']).read_text()))

    @torch.inference_mode()
    def encode(images):
        chunks = []
        for start in range(0, len(images), 6):
            batch = torch.stack([transform(Image.fromarray(image)) for image in images[start:start + 6]]).cuda()
            with torch.amp.autocast('cuda'):
                features = model.forward_features(batch)
                pooled = torch.cat([features[:, 0], features[:, 1:].mean(1)], 1)
            chunks.append(pooled.to(torch.float16).cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)

    (output / 'items').mkdir(parents=True)
    (output / 'records').mkdir()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    records = []
    for index, item in enumerate(ids):
        tick = time.monotonic()
        source = render_root / 'items' / (item + '.npz')
        render_record = records_by_id[item]
        data = read_render(source, item, render_record['artifact_sha256'])
        descriptor = component_descriptors(data, cached[positions[item]], encode)
        parity = None
        if item in config['resource_item_sha256']:
            resource_path = Path(config['resource_output']) / (item + '.npz')
            if sha(resource_path) != config['resource_item_sha256'][item]:
                raise ValueError('Resource descriptor changed')
            with np.load(resource_path, allow_pickle=False) as resource:
                for key in descriptor:
                    if key != 'object_available' and not np.array_equal(descriptor[key], resource[key]):
                        raise ValueError('Resource/full descriptor parity: ' + item + ':' + key)
            parity = True
        artifact = output / 'items' / (item + '.npz')
        np.savez_compressed(artifact, item_id=np.asarray(item), **descriptor)
        record = {'item_id': item, 'render_sha256': sha(source), 'mesh_sha256': render_record['mesh_sha256'],
                  'artifact_sha256': sha(artifact), 'resource_parity': parity,
                  'real_groups': int(data['slot_valid'].sum()), 'visible_groups': int(descriptor['visual_valid'].sum()),
                  'object_available': bool(data['object_available'].item()), 'seconds': time.monotonic() - tick}
        (output / 'records' / (item + '.json')).write_text(json.dumps(record, indent=2) + '\n')
        records.append(record)
        peak = torch.cuda.max_memory_allocated()
        if peak > config['max_vram_bytes']:
            raise RuntimeError('GPU allocation cap exceeded')
        if (index + 1) % 16 == 0 or index + 1 == len(ids):
            progress = {'rows': index + 1, 'total': len(ids), 'seconds': time.monotonic() - started, 'peak_allocated_bytes': peak}
            (output / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
            print(json.dumps(progress), flush=True)
    for path, expected in config['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Input changed during run: ' + path)
    if sha(complete_path) != sha_from_start:
        raise ValueError('Render completion manifest changed during encoding')
    result = {'status': 'completed', 'rows': len(ids), 'records': records, 'labels_read': False, 'fit_performed': False,
              'seconds': time.monotonic() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'render_complete_sha256': sha_from_start, 'source_sha256': sha(__file__),
              'input_sha256': config['input_sha256'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'precision_contract': training_precision_contract()}
    (output / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    configuration = json.loads(Path(parser.parse_args().config).read_text())
    try:
        run(configuration)
    except BaseException as error:
        destination = Path(configuration['output'])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'failure.json').write_text(json.dumps({'error': repr(error), 'traceback': traceback.format_exc()}, indent=2) + '\n')
        raise
