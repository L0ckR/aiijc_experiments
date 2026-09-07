"""Extract the distribution FUSE3 helper into project tools; no system install."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

root = Path('/content/single19_tools')
stage = root / 'fuse3_package'
print('FUSE_STAGE_BEGIN', flush=True)
if stage.exists() and any(stage.iterdir()):
    raise RuntimeError('Stage has files; inspect before retry')
stage.mkdir(exist_ok=True)
print(subprocess.check_output(['apt-cache', 'policy', 'fuse3'], text=True, timeout=15), flush=True)
subprocess.run(['apt-get', 'download', 'fuse3'], cwd=stage, check=True, timeout=90)
packages = list(stage.glob('fuse3_*.deb'))
if len(packages) != 1:
    raise ValueError('Expected one downloaded fuse3 package')
package = packages[0]
extract = stage / 'extracted'
extract.mkdir()
subprocess.run(['dpkg-deb', '-x', str(package), str(extract)], check=True, timeout=30)
helpers = [p for p in extract.rglob('fusermount3') if p.is_file()]
if len(helpers) != 1:
    raise ValueError('Expected one fuse3 helper')
helper = root / 'fusermount3'
if helper.exists():
    raise FileExistsError('Do not overwrite an existing helper')
shutil.copyfile(helpers[0], helper)
helper.chmod(0o755)
linked = subprocess.check_output(['ldd', str(helper)], text=True, timeout=30)
print(linked, flush=True)
if 'not found' in linked:
    raise RuntimeError('Missing dynamic dependency; preserve package and report')
version = subprocess.check_output([str(helper), '--version'], text=True, stderr=subprocess.STDOUT, timeout=30)
with helper.open('rb') as stream:
    helper_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
with package.open('rb') as stream:
    package_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
result = {'helper': str(helper), 'helper_bytes': helper.stat().st_size,
          'helper_sha256': helper_sha, 'version': version, 'ldd': linked,
          'package': package.name, 'package_sha256': package_sha,
          'system_fusermount_unchanged': True, 'mount_attempted': False}
(root / 'fusermount3_installed.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
