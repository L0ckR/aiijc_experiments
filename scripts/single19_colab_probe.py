"""Read-only, credential-free inspection of known project runtime assets."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def main():
    print(json.dumps({'drive_root_exists': Path('/content/drive').is_dir(),
                      'drive_root_is_mount': os.path.ismount('/content/drive'),
                      'my_drive_exists': Path('/content/drive/MyDrive').is_dir(),
                      'project_drive_cache_exists': Path('/content/drive/MyDrive/ai_challenge_main_stage/cache_v1/manifest.json').is_file()}))
    hf_repo = Path.home() / '.cache/huggingface/hub/models--timm--vit_so400m_patch16_siglip_384.v2_webli'
    hf_info = {'siglip_hf_cache': str(hf_repo), 'exists': hf_repo.exists()}
    if hf_repo.exists():
        reference = hf_repo / 'refs/main'
        if reference.is_file():
            revision = reference.read_text().strip()
            hf_info['main_revision'] = revision if re.fullmatch('[0-9a-f]{40}', revision) else 'unexpected_reference_format'
        hf_info['snapshots'] = [{'revision': p.name, 'weight_files': [{'name': w.name, 'bytes': w.stat().st_size}
                                for w in p.iterdir() if w.is_file() and w.suffix in ('.safetensors', '.bin')]}
                                for p in (hf_repo / 'snapshots').glob('*') if p.is_dir()]
    print(json.dumps(hf_info))
    for name in ('full_refit', 'full_refit_dino', 'single19_aug', 'ai_challenge_solution'):
        root = Path('/content') / name
        result = {'root': str(root), 'exists': root.exists()}
        if root.exists():
            result['png_count'] = sum(1 for _ in root.rglob('*.png'))
            result['assets'] = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size}
                                for p in root.rglob('*') if p.is_file() and p.suffix in ('.pt', '.npz', '.npy')]
            for marker in ('job_status.json', 'complete.json', 'images_complete.json', 'fast_pngs_complete.json'):
                p = root / marker
                if p.exists():
                    record = json.loads(p.read_text())
                    result[marker] = {k: record[k] for k in ('stage', 'time', 'rows', 'exitcode', 'all_sha256_verified') if k in record}
            if (root / 'job.pid').exists():
                pid = int((root / 'job.pid').read_text())
                try:
                    os.kill(pid, 0)
                    command = Path(f'/proc/{pid}/cmdline').read_bytes()
                    result['worker_live'] = b'colab' in command and b'.py' in command
                except (ProcessLookupError, FileNotFoundError):
                    result['worker_live'] = False
                result['pid'] = pid
            log = root / 'job.log'
            if log.exists():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    tail = stream.read().decode(errors='replace').splitlines()[-12:]
                result['log_tail'] = [re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', line) for line in tail]
            fast_log = root / 'fast_pngs.log'
            if fast_log.exists():
                with fast_log.open('rb') as stream:
                    stream.seek(max(0, fast_log.stat().st_size - 4096))
                    result['fast_pngs_log_tail'] = stream.read().decode(errors='replace').splitlines()[-6:]
        print(json.dumps(result), flush=True)
    if shutil.which('nvidia-smi'):
        print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.free', '--format=csv,noheader'], text=True))
    print(json.dumps({'disk_free_bytes': shutil.disk_usage('/content').free}))


if __name__ == '__main__':
    main()
