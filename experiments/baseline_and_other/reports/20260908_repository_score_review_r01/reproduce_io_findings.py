"""Small read-only reproductions; never writes a candidate or trains a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def main(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from src.config import SUBMISSION_COLUMNS
    from src.tabular_pipeline import assemble, cleaned_geometry

    with tempfile.TemporaryDirectory(prefix='review_ids_') as temp:
        temp = Path(temp)
        (temp/'test').mkdir()
        (temp/'test'/'present.png').write_bytes(b'fixture: validator never opens PNG')
        (temp/'train.csv').write_text('item_id,OUTPUT:quality\ntrain_fixture,1\n')
        (temp/'test.csv').write_text('item_id\npresent\nmissing\n')
        frame = pd.DataFrame([[0]*10+[1]], columns=SUBMISSION_COLUMNS)
        frame.insert(0, 'item_id', ['present'])
        frame.to_csv(temp/'submission.csv', index=False)
        command = [sys.executable, 'scripts/validate_submission.py', str(temp/'submission.csv'), '--data', str(temp)]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        validator = dict(expected_rows=2, submitted_rows=1, exit_code=run.returncode,
                         stdout=run.stdout, stderr=run.stderr)

    legacy = ['models/fold_*.pt', 'models_runA/fold_*.pt', 'models_runB/fold_*.pt', 'models/catboost/fold_*/*.cbm']
    canonical = ['experiments/baseline_and_other/models/models/fold_*.pt',
                 'experiments/baseline_and_other/models/models_runA/fold_*.pt',
                 'experiments/ensembles/models/models_runB/fold_*.pt',
                 'experiments/baseline_and_other/models/models/catboost/fold_*/*.cbm']
    package = dict(legacy={p: len(list(ROOT.glob(p))) for p in legacy},
                   canonical={p: len(list(ROOT.glob(p))) for p in canonical}, archive_created=False)

    data = ROOT/'data/AIC_data'
    original, _, stat = assemble(data, 'test')
    columns = json.loads((ROOT/'experiments/tabular/models/models_stat_v1/full_train/features.json').read_text())['columns']
    stat_columns = stat.select_dtypes(include=[np.number]).columns.tolist()
    # In-memory equivalent of test_stat_v1.csv retaining IDs/provenance but losing numeric columns.
    incomplete = original.drop(columns=stat_columns)
    def transform(frame):
        return cleaned_geometry(frame).reindex(columns=columns).replace([np.inf, -np.inf], np.nan).astype(float)
    complete_x, incomplete_x = transform(original), transform(incomplete)
    model = CatBoostClassifier()
    model.load_model(ROOT/'experiments/tabular/models/models_stat_v1/full_train/quality.cbm')
    actual = model.predict_proba(complete_x, thread_count=1)[:, 1]
    missing = model.predict_proba(incomplete_x, thread_count=1)[:, 1]
    absent = [c for c in columns if c not in incomplete]
    tabular = dict(rows=len(original), missing_required_columns=len(absent),
                   missing_column_names=absent, inference_accepted=True,
                   changed_raw_probabilities=int(np.count_nonzero(actual != missing)),
                   max_abs_probability_delta=float(np.max(np.abs(actual-missing))),
                   labels_read=False, model_fitted=False, submission_created=False)
    result = dict(validator=validator, package=package, tabular=tabular,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({**result, 'tabular': {k:v for k,v in tabular.items() if k!='missing_column_names'}}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    main(parser.parse_args().out)
