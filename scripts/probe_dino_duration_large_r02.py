"""CPU-only lineage/order preflight for the fixed six-epoch DINO experiment."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.train_dino_duration_large_r01 import planned_orders, schedule_learning_rates, split_ids, same_preprocessing
from scripts.train_dino_dense_depth_screen import js, sha
from scripts.evaluate_dino_dense_depth_extended import transform_geometry
from scripts.refit_seven_gpu_producer import fit_geometry_frame
from src.nested_seven_contract import ids_sha256
from src.precision_contract import training_precision_contract
from src.tabular_pipeline import assemble, cleaned_geometry


def main(config_path):
    config = json.loads(config_path.read_text())
    out = Path(config['output']) / 'preflight_r02'
    if out.exists():
        raise FileExistsError('fresh preflight directory required')
    for path, digest in config['input_sha256'].items():
        assert sha(path) == digest, path
    train, calibration, held = split_ids(config)
    source = Path(config['source_report'])
    scaler = json.loads(Path(config['preprocessing_source']).read_text())
    assert scaler['fit_ids_sha256'] == ids_sha256(train)
    frame = cleaned_geometry(assemble(Path('data/AIC_data'), 'train')[0])
    reproduced_geometry = transform_geometry(frame, train + calibration + held, scaler)
    source_config = json.loads(Path(config['source_config']).read_text())
    schema = json.loads(Path(source_config['geometry_schema']).read_text())['columns']
    original_geometry, original_scaler = fit_geometry_frame(
        frame.loc[:, schema], train, calibration + held, 'all_cleaned_fit_only')
    assert same_preprocessing(scaler, original_scaler)
    assert np.array_equal(reproduced_geometry, original_geometry)
    assert not torch.cuda.is_initialized(), 'This preflight must not allocate CUDA'
    out.mkdir(parents=True)
    records = []
    for seed in (42, 43):
        warm_path = Path(config['source_models']) / f'warm_{seed}.pt'
        warm = torch.load(warm_path, map_location='cpu', weights_only=False)
        checkpoint_path = Path(config['source_models']) / f'depth4_seed{seed}.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        assert warm['seed'] == checkpoint['seed'] == seed
        assert warm['train_ids'] == checkpoint['training_ids'] == train
        assert same_preprocessing(warm['preprocessing'], scaler) and same_preprocessing(checkpoint['preprocessing'], scaler)
        assert warm['precision_contract'] == checkpoint['precision_contract'] == training_precision_contract()
        assert checkpoint['epochs'] == 3 and checkpoint['depth'] == 4
        assert checkpoint['updates'] == {'successful': 2049, 'skipped': 0}
        assert checkpoint['warm_sha256'] == sha(warm_path)
        assert checkpoint['config_sha256'] == sha(Path(config['source_config']))
        orders = planned_orders(train, seed, epochs=6, workers=2)
        historical = json.loads((source / f'depth4_seed{seed}_orders.json').read_text())
        assert orders[:3] == historical
        assert len(orders) == 6 and all(sorted(order) == sorted(train) for order in orders)
        js(out / f'seed{seed}_orders.json', orders)
        with np.load(source / f'depth4_seed{seed}_predictions.npz', allow_pickle=False) as archive:
            assert archive['item_id'].astype(str).tolist() == calibration + held
            assert archive['probability'].shape == (3503, 11)
            assert np.isfinite(archive['probability']).all()
            assert np.isin(archive['prediction'], [0, 1]).all()
        records.append({'training_seed': seed, 'first_three_orders_exact': True,
                        'six_orders_sha256': sha(out / f'seed{seed}_orders.json'),
                        'warm_sha256': sha(warm_path), 'source_checkpoint_sha256': sha(checkpoint_path)})
        print(json.dumps(records[-1]), flush=True)
    js(out / 'results.json', {'status': 'passed', 'records': records,
                             'config_sha256': sha(config_path), 'cpu_only': True,
                             'saved_geometry_exact_to_source_refit': True,
                             'learning_rates': schedule_learning_rates(6),
                             'no_target_metric_or_gpu_training': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    main(parser.parse_args().config)
