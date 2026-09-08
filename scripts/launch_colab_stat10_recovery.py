"""Launch the hash-pinned r02 inference recovery in the existing Colab runtime."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path('/content/audit_stat10_replay_r01')
pins = {
    'scripts/reproduce_stat10_from_raw_r02.py': 'fbee3c07eea52062f0d7d919458bd736449ceca018d057c2f0fb0e7cd7074307',
    'config_recovery_r02.json': '8adc46846f594a0596c3961dcc42dd544bb746fa5b77b4e129f1bf34c54daf45',
}
for name, expected in pins.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise ValueError('Recovery input checksum: ' + name)
receipt = root / 'recovery_launch_r02.json'
if receipt.exists():
    raise FileExistsError('Recovery already dispatched; inspect progress')
with (root / 'inference_recovery_r02.log').open('w') as log:
    process = subprocess.Popen(
        [sys.executable, 'scripts/reproduce_stat10_from_raw_r02.py', '--config', 'config_recovery_r02.json'],
        cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
result = {'remote_pid': process.pid, 'source_sha256': pins}
receipt.write_text(json.dumps(result, indent=2))
print(json.dumps(result))
