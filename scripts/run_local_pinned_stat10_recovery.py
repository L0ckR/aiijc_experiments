"""Run the unchanged r03 recovery in an isolated local CUDA runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact_result(result):
    return (result.get('exact_binary_reproduction') is True
            and type(result.get('changed_cells_vs_reference')) is int
            and result['changed_cells_vs_reference'] == 0
            and result.get('submission_sha256') == '6f58e5c92515d34205ae47b29b0d06db74fcc832be4e8aea643e46a462498720'
            and result.get('submission_sha256') == result.get('reference_sha256'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    report = cfg_path.parent
    started = time.monotonic()

    def status(stage, **extra):
        record = {'stage': stage, 'pid': os.getpid(), 'seconds': time.monotonic()-started, **extra}
        temporary = report/'status.tmp'
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(report/'status.json')
        print(json.dumps(record), flush=True)

    def run(command, cwd=None):
        with (report/'runtime_install.log').open('a') as log:
            subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    env = os.environ.copy()
    external = Path(cfg['external_root'])
    env.update(UV_CACHE_DIR=str(external/'uv_cache'), TMPDIR=str(external/'tmp'),
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    try:
        status('verifying_sources')
        for path, digest in cfg['source_sha256'].items():
            if sha(path) != digest:
                raise ValueError('Source checksum mismatch: '+path)
        if sha(cfg['recovery_archive']) != cfg['recovery_archive_sha256']:
            raise ValueError('Recovery archive checksum mismatch')
        external.mkdir(exist_ok=False)
        (external/'tmp').mkdir()
        work = external/'payload'
        work.mkdir()
        base = Path(cfg['base_payload'])
        # Heavy inputs are read-only reused; the new work/output paths are distinct.
        for path in base.iterdir():
            if path.name in ('weights', 'reference'):
                (work/path.name).symlink_to(path, target_is_directory=True)
            elif path.name in ('src', 'scripts'):
                shutil.copytree(path, work/path.name, ignore=shutil.ignore_patterns('__pycache__'))
            elif path.name in ('raw_ranges.json', 'recipes.json', 'test.csv', 'train_ids.json'):
                shutil.copyfile(path, work/path.name)
        (work/'raw').mkdir()
        for path in (base/'raw').glob('*.png'):
            (work/'raw'/path.name).symlink_to(path.resolve())
        if len(list((work/'raw').iterdir())) != 669:
            raise ValueError('Local PNG coverage must be exactly 669')
        with tarfile.open(cfg['recovery_archive']) as archive:
            archive.extractall(work, filter='data')
        shutil.copyfile(cfg['replay_config'], work/'config_local.json')
        status('installing_isolated_runtime')
        python = external/'venv/bin/python'
        run([cfg['uv'], 'venv', '--python', sys.executable, str(external/'venv')])
        run([cfg['uv'], 'pip', 'install', '--python', str(python), '--index-url',
             'https://download.pytorch.org/whl/cu128', 'torch==2.11.0', 'torchvision==0.26.0'])
        pins = cfg['runtime_pins']
        run([cfg['uv'], 'pip', 'install', '--python', str(python),
             *[name+'=='+version for name, version in pins.items()], 'requests'])
        status('probing_cuda')
        probe = """import importlib.metadata as m,json,sys,torch,torchvision,timm,numpy,scipy,pandas,catboost,sklearn,PIL
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text()); actual={k:m.version(k) for k in cfg['runtime_pins']}
assert all(actual[k].split('+')[0]==v for k,v in cfg['runtime_pins'].items())
assert torch.cuda.is_available()
assert (torch.ones(4,device='cuda')*2).sum().item()==8
Path(sys.argv[2]).write_text(json.dumps({'status':'PASS','actual':actual,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'python':sys.version,'environment':sys.prefix},indent=2))
"""
        run([str(python), '-c', probe, str(cfg_path), str(report/'runtime_gate.json')])
        status('running_local_gpu_recovery')
        with (report/'inference.log').open('w') as log:
            process = subprocess.Popen([str(python), 'scripts/reproduce_stat10_from_raw_r03.py',
                                        '--config', 'config_local.json'], cwd=work, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            status('running_local_gpu_recovery', inference_pid=process.pid)
            if process.wait() != 0:
                raise RuntimeError('Replay process failed; inspect inference.log')
        output = work/json.loads(Path(cfg['replay_config']).read_text())['output']
        for path in output.iterdir():
            if path.is_file():
                shutil.copyfile(path, report/path.name)
        result = json.loads((report/'results.json').read_text())
        if not exact_result(result):
            raise ValueError('Exact binary and byte reproduction gate failed')
        (report/'execution.json').write_text(json.dumps({
            'status': 'PASS', 'host': 'local', 'colab_execution': False,
            'runner_sha256': sha(work/'scripts/reproduce_stat10_from_raw_r03.py'),
            'config_sha256': sha(cfg_path), 'replay_config_sha256': sha(work/'config_local.json'),
            'total_seconds': time.monotonic()-started,
            'submission_sha256': sha(report/'submission.csv'),
        }, indent=2))
        status('completed', changed_cells=result['changed_cells_vs_reference'], device=result['device'])
    except Exception as error:
        status('failed', error_type=type(error).__name__)
        raise


if __name__ == '__main__':
    main()
