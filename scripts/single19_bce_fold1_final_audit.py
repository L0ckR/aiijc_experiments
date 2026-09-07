"""Snapshot completed three-epoch BCE fold1 and compare equal-budget metric training."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    source = Path('models_research/single19_siglip_bce_fold1')
    destination = Path('reports/single19_bce_fold1_final')
    baseline = Path('reports/single19_metric_fold1_final/oof_image_fold_1.csv')
    if destination.exists():
        raise FileExistsError('Final audit already exists; preserve immutable snapshot')
    baseline_snapshot = json.loads((baseline.parent / 'snapshot.json').read_text())
    if baseline_snapshot['completed_epochs'] != [1, 2, 3] or hashlib.sha256(baseline.read_bytes()).hexdigest() != baseline_snapshot['probability_sha256']:
        raise ValueError('Need verified immutable completed three-epoch metric baseline')
    history_bytes = (source / 'history.json').read_bytes()
    history = json.loads(history_bytes)
    if [record['epoch'] for record in history] != [1, 2, 3]:
        print('PENDING: validation history does not yet contain epochs 1, 2, 3')
        return 2
    best = max(history, key=lambda record: record['metrics']['score'])
    probability_bytes = (source / 'oof_image_fold_1.csv').read_bytes()
    config_bytes = (source / 'config.json').read_bytes()
    baseline_config = json.loads((baseline.parent / 'config.json').read_text())
    candidate_config = json.loads(config_bytes)
    if candidate_config['loss'] != 'bce' or baseline_config['loss'] != 'metric':
        raise ValueError('Expected BCE candidate and metric baseline')
    def normalized(config):
        config = dict(config)
        for key, default in [('normal_flip', False), ('unfreeze_pool', False), ('stop_after_epochs', None), ('gpu_memory_gib', None)]:
            config.setdefault(key, default)
        return {key: value for key, value in config.items() if key not in ('output', 'loss')}
    if normalized(candidate_config) != normalized(baseline_config):
        raise ValueError('Training configurations differ beyond loss/output')
    import csv, io
    candidate_ids = [row['item_id'] for row in csv.DictReader(io.StringIO(probability_bytes.decode()))]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError('Duplicate OOF rows')
    with tempfile.TemporaryDirectory(prefix='single19-final-audit-', dir='reports') as temporary:
        temp = Path(temporary)
        for name, content in [('history.json', history_bytes), ('config.json', config_bytes),
                              ('oof_image_fold_1.csv', probability_bytes)]:
            (temp / name).write_bytes(content)
        command = [sys.executable, 'scripts/compare_single_models.py', '--fold', '1',
                   '--baseline', str(baseline), '--candidate', str(temp / 'oof_image_fold_1.csv'),
                   '--out', str(temp / 'comparison.json')]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=120)
        report = json.loads((temp / 'comparison.json').read_text())
        actual = report['results']['candidate']['same_rows_tuned']['score']
        if abs(actual - best['metrics']['score']) > 1e-8:
            raise RuntimeError('OOF does not yet match best completed history epoch; retry after writer finishes')
        if history_bytes != (source / 'history.json').read_bytes() or probability_bytes != (source / 'oof_image_fold_1.csv').read_bytes() or config_bytes != (source / 'config.json').read_bytes():
            raise RuntimeError('Source changed during audit; no final snapshot published')
        report['paths']['candidate'] = str(destination / 'oof_image_fold_1.csv')
        (temp / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
        metadata = {'source': str(source), 'captured_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'completed_epochs': [1, 2, 3], 'selected_best_epoch': best['epoch'],
                    'probability_sha256': hashlib.sha256(probability_bytes).hexdigest(),
                    'baseline': str(baseline), 'baseline_selected_best_epoch': baseline_snapshot['selected_best_epoch'],
                    'baseline_probability_sha256': baseline_snapshot['probability_sha256'],
                    'same_as_metric_final_snapshot': probability_bytes == baseline.read_bytes(),
                    'equal_training_budget_and_config_except_loss': True,
                    'source_head_sha256': hashlib.sha256(Path(candidate_config['head']).read_bytes()).hexdigest(),
                    'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'note': 'Each loss evaluated using its best checkpoint after the same three-epoch training budget. Positive delta means BCE minus metric. Same-fold cross-calibration and paired bootstrap, not pristine validation; no weights copied.'}
        (temp / 'snapshot.json').write_text(json.dumps(metadata, indent=2) + '\n')
        temp.rename(destination)
        for file in destination.iterdir():
            file.chmod(0o444)
    print(json.dumps({'snapshot': metadata, 'results': report['results'], 'delta': report['delta'],
                      'paired_bootstrap_95': report['paired_bootstrap_95']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
