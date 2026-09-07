"""Bounded CPU audit after exact true512 producer pipeline terminates."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib, json, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

def identity(pid):
    try:
        p = Path('/proc') / str(pid)
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'starttime': fields[19], 'cmd_sha256': sha(p / 'cmdline')}
    except FileNotFoundError:
        return None

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    pid = 457429
    expected = identity(pid)
    assert expected and expected['starttime'] == '20405241'
    assert b'scripts/single19_resolution512_pipeline.py' in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    provenance_path = Path('reports/single19_resolution512_provenance.json')
    provenance = json.loads(provenance_path.read_text())
    provenance_sha = sha(provenance_path)
    assert provenance['pipeline_pid'] == pid
    assert all(sha(p) == h for p,h in provenance['source_sha256'].items())
    deadline = time.monotonic() + 21600
    print(json.dumps({'stage': 'waiting_exact_pipeline_terminal', 'pid': pid, 'identity': expected}), flush=True)
    while True:
        current = identity(pid)
        if current is None:
            break
        assert current == expected, 'PID identity changed'
        if time.monotonic() >= deadline:
            raise TimeoutError('Six-hour audit dependency deadline; no producer actions')
        time.sleep(60)
    status = json.loads(Path('reports/single19_resolution512_status.json').read_text())
    assert status['stage'] == 'complete' and status['exitcode'] == 0
    source = Path('reports/single19_resolution512_fold1')
    assert sha(provenance_path) == provenance_sha
    assert all(sha(p) == h for p,h in provenance['source_sha256'].items())
    destination = Path('reports/single19_resolution512_fold1_independent')
    assert not destination.exists()
    import pandas as pd
    from sklearn.metrics import average_precision_score
    labels = pd.read_csv('data/AIC_data/train.csv', dtype={'item_id': str}).set_index('item_id')
    with tempfile.TemporaryDirectory(prefix='resolution512-independent-', dir='reports') as temp:
        stage = Path(temp)
        hashes = {}
        for name in ['config.json', 'history.json', 'oof_image_fold_1.csv', 'review.json']:
            p = source / name
            assert p.stat().st_mode & 0o222 == 0
            hashes[name] = sha(p)
            (stage / ('producer_review.json' if name == 'review.json' else name)).write_bytes(p.read_bytes())
        cfg = json.loads((stage / 'config.json').read_text())
        history = json.loads((stage / 'history.json').read_text())
        assert [x['epoch'] for x in history] == [1]
        reference_cfg = json.loads(Path('reports/single19_pool_fold1_independent/config.json').read_text())
        exclude = {'output', 'image_size', 'source_image_size', 'effective_image_size', 'gpu_memory_gib'}
        assert {k:v for k,v in cfg.items() if k not in exclude} == {k:v for k,v in reference_cfg.items() if k not in exclude}
        assert cfg['unfreeze_blocks'] == reference_cfg['unfreeze_blocks'] == 4
        assert cfg['image_size'] == cfg['effective_image_size'] == 512 and cfg['source_image_size'] == 384
        assert cfg['epochs'] == 3 and cfg['stop_after_epochs'] == 1
        candidate = stage / 'oof_image_fold_1.csv'
        frame = pd.read_csv(candidate, dtype={'item_id': str}).set_index('item_id')
        assert len(frame) == 2965 and frame.index.is_unique
        aps = {'resolution512': float(average_precision_score(labels.loc[frame.index, 'OUTPUT:quality'], frame['p_OUTPUT:quality']))}
        comparisons = {}
        for name, baseline in [('metric_last4', Path('reports/single19_metric_fold1_epoch1/oof_image_fold_1.csv')), ('pool_last4', Path('reports/single19_pool_fold1_independent/oof_image_fold_1.csv'))]:
            p = pd.read_csv(baseline, dtype={'item_id': str}).set_index('item_id')
            assert p.index.is_unique and set(p.index) == set(frame.index)
            aps[name] = float(average_precision_score(labels.loc[frame.index, 'OUTPUT:quality'], p.loc[frame.index, 'p_OUTPUT:quality']))
            subprocess.run([sys.executable, 'scripts/compare_single_models.py', '--fold', '1', '--baseline', str(baseline), '--candidate', str(candidate), '--out', str(stage / (name + '.json'))], check=True, timeout=120, stdout=subprocess.DEVNULL)
            r = json.loads((stage / (name + '.json')).read_text())
            assert abs(r['results']['candidate']['same_rows_tuned']['score'] - history[0]['metrics']['score']) < 1e-8
            r['paths']['candidate'] = str(destination / candidate.name)
            (stage / (name + '.json')).write_text(json.dumps(r, indent=2) + '\n')
            comparisons[name] = {'delta':r['delta'], 'ci95':r['paired_bootstrap_95'], 'candidate':r['results']['candidate'], 'baseline':r['results']['baseline']}
        assert all(sha(source / n) == h for n,h in hashes.items())
        checkpoint = Path('models_research/single19_siglip_resolution512_fold1/fold_1.pt')
        with checkpoint.open('rb') as f: checkpoint_sha = hashlib.file_digest(f, 'sha256').hexdigest()
        result = {'status':'complete', 'checkpoint_sha256':checkpoint_sha, 'pipeline_provenance_sha256':provenance_sha, 'source_pins':provenance['source_sha256'], 'source_hashes':hashes, 'wait_identity':expected, 'quality_ap':aps, 'comparisons':comparisons, 'note':'Same fold1 and one executed epoch/horizon3; Primary 384 pool+last4 control matches recipe except resolution and memory cap; positional interpolation is part of resolution treatment. Last4 is secondary. Reused development fold, no pristine generalization claim. No training or GPU by auditor.'}
        (stage / 'review.json').write_text(json.dumps(result, indent=2) + '\n')
        stage.rename(destination)
        for p in destination.iterdir():
            p.chmod(0o444)
        print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
