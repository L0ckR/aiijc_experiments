"""Paired TF32 diagnostic for a known threshold-sensitive test object."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scripts.predict import infer
from src.config import TARGET_COLUMNS
from src.data import MultiViewDataset
from src.model import MultiViewNet
from src.paths import build_file_index, resolve_split_dir


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / 'data/AIC_data'
    item = '0d8053f9-d6b6-4581-96fb-76614ea5859c'
    index = build_file_index(resolve_split_dir(data, 'test'), '.png')
    ids = sorted(index)
    position = ids.index(item)
    batch_ids = ids[position // 4 * 4:position // 4 * 4 + 4]
    batch_position = batch_ids.index(item)
    frame = pd.DataFrame({'item_id': batch_ids})
    geometry = pd.read_csv(data / 'test_features.csv', dtype={'item_id': str})
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for paired TF32 diagnostic')
    torch.set_num_threads(2)
    original = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    result = {'item_id': item, 'batch_ids': batch_ids, 'original_tf32_flags': original,
              'note': 'One-object diagnostic with original batch-of-four context. '
                      'No reference predictions, model weights or thresholds changed.', 'families': {}}
    try:
        for family, cloud in [('models', 'colab_base_probabilities.csv'), ('models_runA', 'colab_runA_probabilities.csv')]:
            directory = root / family
            modes = {'original': [], 'tf32_off': []}
            for checkpoint in sorted(directory.glob('fold_*.pt')):
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                dataset = MultiViewDataset(frame, index, geometry[['item_id', *saved['feature_names']]], saved['image_size'], False)
                dataset.geometry = (dataset.geometry - saved['geometry_mean']) / saved['geometry_std']
                loader = DataLoader(dataset, batch_size=4, num_workers=0)
                model = MultiViewNet(len(saved['feature_names']), len(TARGET_COLUMNS), saved['backbone'], pretrained=False).to('cuda', memory_format=torch.channels_last)
                model.load_state_dict(saved['model']); model.eval()
                for mode, flags in [('original', original), ('tf32_off', (False, False))]:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
                    modes[mode].append(infer(model, loader, torch.device('cuda'))[batch_position])
                del model
                torch.cuda.empty_cache()
                print(f'Completed {checkpoint.name} in {family}', flush=True)
            columns = [f'p_{c}' for c in TARGET_COLUMNS]
            reference = pd.read_csv(directory / 'test_image_probabilities.csv', dtype={'item_id': str}).set_index('item_id').loc[item, columns].to_numpy(float)
            remote = pd.read_csv(root / 'outputs' / cloud, dtype={'item_id': str}).set_index('item_id').loc[item, columns].to_numpy(float)
            family_result = {}
            for mode, values in modes.items():
                p = np.mean(values, axis=0)
                family_result[mode] = {'probabilities': dict(zip(TARGET_COLUMNS, p.tolist())),
                                       'max_abs_vs_wsl': float(np.abs(p-reference).max()),
                                       'max_abs_vs_colab': float(np.abs(p-remote).max()),
                                       'intersection_vs_colab': float(p[2]-remote[2])}
            result['families'][family] = family_result
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = original
    (root / 'reports/precision_diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
