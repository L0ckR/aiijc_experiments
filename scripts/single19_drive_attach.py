"""Attach only the cache folder read-only using existing, short-lived Drive access.

Refresh tokens/client secrets remain local. The remote token file is removed
after mount startup. root_folder_id is a filesystem boundary, not an OAuth scope.
"""
import argparse
import configparser
import datetime
import json
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path


def execution_command(command, bounded=False):
    if bounded and command[:2] == ['colab', 'exec']:
        return ['/home/lockr/.local/share/uv/tools/google-colab-cli/bin/python',
                str(Path(__file__).with_name('single19_colab_bounded.py'))] + command[1:]
    return command


def access_only(token, now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    expiry = datetime.datetime.fromisoformat(token['expiry'].replace('Z', '+00:00'))
    if not token.get('access_token') or expiry.tzinfo is None or (expiry - now).total_seconds() < 300:
        raise ValueError('A valid local Drive access token with at least five minutes remaining is required')
    return {key: token[key] for key in ('access_token', 'token_type', 'expiry') if key in token}


REMOTE_START = '''from pathlib import Path
import json,os,subprocess,time
base=Path('/content/single19_tools')
auth=Path('__AUTH_PATH__')
mount=Path('/content/drive_cache')
process=None
try:
 if os.path.ismount(mount):
  raise RuntimeError('Cache mount already present; inspect before reattaching')
 else:
  if mount.exists() and any(mount.iterdir()):raise RuntimeError('Mount directory is not empty')
  mount.mkdir(exist_ok=True)
  auth.chmod(0o600)
  command=[str(base/'rclone'),'mount','cache:',str(mount),'--config',str(auth),
   '--read-only','--dir-cache-time','5m','--poll-interval','0','--vfs-cache-mode','off',
   '--tpslimit','1','--tpslimit-burst','1','--log-level','ERROR',
   '--log-file',str(base/'drive_mount.log')]
  log=(base/'drive_mount_console.log').open('w')
  env=dict(os.environ,PATH=str(base)+os.pathsep+os.environ.get('PATH',''))
  process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
  for attempt in range(60):
   if os.path.ismount(mount):break
   if process.poll() is not None:raise RuntimeError('Read-only mount process exited; inspect sanitized mount log')
   time.sleep(1)
  if not os.path.ismount(mount):raise RuntimeError('Read-only mount did not become ready in 60 seconds')
  (base/'drive_mount.pid').write_text(str(process.pid))
  print(json.dumps({'mounted':str(mount),'pid':process.pid,'read_only':True,'refresh_token_exported':False}))
except Exception:
 if process is not None and process.poll() is None:
  process.terminate()
  try:process.wait(timeout=5)
  except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
 raise
finally:
 auth.unlink(missing_ok=True)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='single19-aug')
    parser.add_argument('--config', default='/home/lockr/.config/rclone/rclone.conf')
    parser.add_argument('--remote', default='gdrive')
    parser.add_argument('--folder-id', default='1cUl93nMSx-icKAzpoJcHb1toIccxXMOU')
    parser.add_argument('--bounded-exec', action='store_true', help='Use the process-local Colab SDK timeout workaround')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.folder_id):
        raise ValueError('Invalid cache folder ID')
    original = configparser.ConfigParser(interpolation=None)
    original.read(args.config)
    token = access_only(json.loads(original[args.remote]['token']))
    remote_directory = '/content/single19_tools/drive_auth_' + uuid.uuid4().hex
    remote_auth = remote_directory + '/drive_access.conf'
    def run(command):
        command = execution_command(command, args.bounded_exec)
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        safe = result.stdout + result.stderr
        safe = safe.replace(token['access_token'], 'REDACTED')
        safe = re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', safe)
        if result.returncode:
            raise RuntimeError(safe[-2000:])
        print(safe[-2000:], flush=True)
        return safe
    with tempfile.TemporaryDirectory(prefix='single19-drive-access-') as directory:
        credential = Path(directory) / 'drive_access.conf'
        handle = os.open(credential, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(handle, 'w') as stream:
            stream.write('[cache]\ntype = drive\nroot_folder_id = ' + args.folder_id +
                         '\nskip_shortcuts = true\ntoken = ' + json.dumps(token) + '\n')
        script = Path(directory) / 'mount.py'
        script.write_text(REMOTE_START.replace('__AUTH_PATH__', remote_auth))
        cleanup = Path(directory) / 'cleanup.py'
        cleanup.write_text('from pathlib import Path\n' + f'p=Path({remote_auth!r})\n' +
            "p.unlink(missing_ok=True)\ntry:p.parent.rmdir()\nexcept FileNotFoundError:pass\nprint('REMOTE_AUTH_REMOVED')\n")
        prepare = Path(directory) / 'prepare.py'
        watchdog = 'import time\ntime.sleep(120)\n' + cleanup.read_text()
        prepare.write_text('from pathlib import Path\nimport subprocess,sys\n' +
            "assert Path('/content/single19_tools/rclone').is_file()\n" +
            f'Path({remote_directory!r}).mkdir(mode=0o700,exist_ok=False)\n' +
            f'subprocess.Popen([sys.executable,"-c",{watchdog!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)\n' +
            "print('AUTH_READY_WITH_CLEANUP')\n")
        try:
            ready = run(['colab', 'exec', '-s', args.session, '-f', str(prepare), '--timeout', '30'])
            if 'AUTH_READY_WITH_CLEANUP' not in ready:
                raise RuntimeError('Private remote directory and cleanup watchdog were not confirmed')
            run(['colab', 'upload', '-s', args.session, str(credential), remote_auth])
            mounted = run(['colab', 'exec', '-s', args.session, '-f', str(script), '--timeout', '75'])
            if '"mounted": "/content/drive_cache"' not in mounted:
                raise RuntimeError('Remote mount success was not confirmed')
        finally:
            try:
                run(['colab', 'exec', '-s', args.session, '-f', str(cleanup), '--timeout', '30'])
            except Exception:
                print('REMOTE_AUTH_CLEANUP_UNCONFIRMED; preinstalled 120-second watchdog remains responsible', flush=True)


if __name__ == '__main__':
    main()
