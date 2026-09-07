"""Full isolated FP32 replay compared against the actual Colab T4 artifact."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / 'outputs/fp32_replay'
    if output.exists():
        raise FileExistsError('Replay directory already exists; inspect the original job before retrying.')
    cloud = ROOT / 'outputs/colab_submission.csv'
    if not cloud.exists():
        raise FileNotFoundError('Download the actual Colab reference before this comparison')
    output.mkdir(parents=True)
    tracked = [ROOT / 'archive/submissions_2026-09-05/submission_runB_per_class_platform.csv']
    tracked += [ROOT / family / 'test_image_probabilities.csv' for family in ['models', 'models_runA', 'models_runB']]
    tracked.append(ROOT / 'models/test_geometry_probabilities.csv')
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    (output / 'original_sha256.json').write_text(json.dumps(before, indent=2) + '\n')

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

    for family in ['models', 'models_runA', 'models_runB']:
        destination = output / family
        destination.mkdir()
        args = ['scripts/predict.py', '--data', 'data/AIC_data', '--models', family,
                '--out', str(destination / 'submission.csv'),
                '--probabilities-out', str(destination / 'probabilities.csv'),
                '--raw-probabilities-dir', str(destination), '--disable-tf32',
                '--batch-size', '4', '--workers', '2']
        if family != 'models':
            args.append('--image-only')
        print('Starting', family, flush=True)
        run(*args)
    config = json.loads((ROOT / 'models/ensemble_runB_per_class.json').read_text())
    config['test_sources'] = [str(p.relative_to(ROOT)) for p in [
        output / 'models/test_image_probabilities.csv', output / 'models_runA/test_image_probabilities.csv',
        output / 'models/test_geometry_probabilities.csv', output / 'models_runB/test_image_probabilities.csv']]
    config_path = output / 'ensemble.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    actual = output / 'submission.csv'
    run('scripts/predict_runB_blend.py', '--config', str(config_path), '--out', str(actual))
    run('scripts/validate_submission.py', str(actual), '--data', 'data/AIC_data')
    for path, digest in before.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Original artifact changed: {path}')
    run('scripts/compare_reproduction.py', '--reference', str(cloud), '--actual', str(actual),
        '--reference-probabilities', str(ROOT / 'outputs/colab_submission.probabilities.csv'),
        '--actual-probabilities', str(actual.with_suffix('.probabilities.csv')),
        '--config', str(config_path), '--out', 'reports/fp32_colab_comparison.json')


if __name__ == '__main__':
    main()
