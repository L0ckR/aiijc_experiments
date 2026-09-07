"""Detached isolated fold-zero experiment with explicit terminal status."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path.cwd()
    def status(stage, **extra):
        record = {'stage': stage, 'time': time.time(), **extra}
        (root / 'job_status.json').write_text(json.dumps(record))
        print(json.dumps(record), flush=True)
    try:
        status('verifying_bundle')
        manifest = json.loads((root / 'bundle_manifest.json').read_text())
        for name, digest in manifest['sha256'].items():
            with (root / name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError('Bundle file hash mismatch: ' + name)
        status('installing')
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'timm==1.0.29', 'pandas', 'scipy', 'scikit-learn', 'iterative-stratification', 'requests', 'tqdm'], check=True)
        status('downloading_pngs')
        subprocess.run([sys.executable, 'scripts/download_refit_pngs.py'], check=True)
        target = root / 'data/AIC_data/train'
        if target.exists() or target.is_symlink():
            raise FileExistsError('Fresh isolated image link required')
        target.symlink_to(root / 'images', target_is_directory=True)
        command = [sys.executable, 'scripts/finetune_dinov2.py', '--data', 'data/AIC_data',
                   '--head', 'models_siglip2_so400m_bce/fold_0.pt',
                   '--backbone', 'vit_so400m_patch16_siglip_384.v2_webli', '--epochs', '3',
                   '--unfreeze-blocks', '4', '--batch-size', '1', '--accumulation', '8',
                   '--workers', '2', '--grad-scale', '1024', '--loss', 'metric', '--normal-flip']
        env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
        status('gradient_smoke')
        subprocess.run(command + ['--output', 'smoke', '--smoke-steps', '2'], check=True, env=env)
        status('training_fold0', training_rows=5961, validation_rows=3003)
        subprocess.run(command + ['--output', 'result'], check=True, env=env)
        for name in ('result/fold_0.pt', 'result/oof_image_fold_0.csv', 'result/history.json'):
            if not (root / name).is_file():
                raise FileNotFoundError(name)
        complete = {'stage': 'complete', 'exitcode': 0, 'time': time.time(),
                    'training_folds': [1, 2], 'validation_fold': 0, 'full_refit': False,
                    'note': 'Development fold0 checkpoint selection; cross-calibration still required locally.'}
        (root / 'complete.json').write_text(json.dumps(complete))
        status('complete', exitcode=0)
    except Exception as error:
        status('failed', exitcode=getattr(error, 'returncode', 1), error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    main()
