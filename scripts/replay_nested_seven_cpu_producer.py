#!/usr/bin/env python3
"""Label-free independent replay gate for one nested CPU producer artifact."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TARGET_COLUMNS
from src.nested_seven_contract import CPU_SOURCES, ids_sha256, validate_job, validate_plan
from scripts.nested_seven_cpu_producer import digest, source_frame, validate_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('refusing to overwrite replay report')
    master = json.loads(args.config.read_text())
    job = json.loads(args.job.read_text())
    plan = json.loads(Path(master['splits']).read_text())
    validate_plan(plan); validate_job(job, plan); validate_hashes(master)
    if job['source'] not in CPU_SOURCES:
        raise ValueError('not a CPU source')
    recipes = json.loads(Path(master['cpu_recipe_file']).read_text())
    report_path = Path(job['output_dir']) / 'fit_report.json'
    pred_path = Path(job['output_dir']) / 'predictions.npz'
    report = json.loads(report_path.read_text())
    if report['job_id'] != job['id'] or report['source'] != job['source']:
        raise ValueError('artifact job/source mismatch')
    if report['fit_id_sha256'] != ids_sha256(job['fit_ids']) or report['predict_id_sha256'] != ids_sha256(job['predict_ids']):
        raise ValueError('artifact ID checksum mismatch')
    saved = np.load(pred_path, allow_pickle=False)
    ids = saved['item_id'].astype(str).tolist(); expected = job['predict_ids']
    if ids != expected or saved['probability'].shape != (len(expected), 11):
        raise ValueError('stored prediction IDs or shape mismatch')
    frame, _ = source_frame(job['source'], recipes, Path(recipes['data_root']))
    columns = report['preprocessing']['cleaner_columns']
    if not set(columns) <= set(frame.columns):
        raise ValueError('saved cleaner columns absent from raw feature universe')
    x = frame.loc[expected, columns].replace([np.inf, -np.inf], np.nan).astype(float)
    replay = np.zeros((len(expected), 11), dtype=np.float32)
    model_hashes = {}
    for j, target in enumerate(TARGET_COLUMNS):
        row = next((x for x in report['checkpoints'] if x['target'] == target), None)
        if row is None:
            raise ValueError('missing target checkpoint')
        checkpoint = Path(row['path'])
        actual = digest(checkpoint)
        if actual != row['model_state_sha256']:
            raise ValueError('model state hash mismatch')
        model = CatBoostClassifier(); model.load_model(checkpoint)
        replay[:, j] = model.predict_proba(x)[:, 1]
        model_hashes[target] = actual
    if not np.isfinite(replay).all() or np.any(replay < 0) or np.any(replay > 1):
        raise ValueError('invalid replay probability')
    delta = float(np.abs(replay - saved['probability']).max())
    if delta > 1e-12:
        raise ValueError(f'replay mismatch max_abs={delta}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'status':'PASS','label_free':True,'job_id':job['id'],'source':job['source'],'prediction_sha256':digest(pred_path),'fit_report_sha256':digest(report_path),'model_state_hashes':model_hashes,'max_abs_delta':delta,'source_sha256':{'runner':digest(__file__),'master':digest(args.config),'job':digest(args.job),'splits':digest(master['splits']),'cpu_recipes':digest(master['cpu_recipe_file'])}},indent=2)+'\n')

if __name__ == '__main__':
    main()
