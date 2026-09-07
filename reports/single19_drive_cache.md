# Reusable Google Drive training cache

User-authorized destination: `gdrive:ai_challenge_main_stage/cache_v1`.
Drive folder ID: `1cUl93nMSx-icKAzpoJcHb1toIccxXMOU`.
Local source: `outputs/single19_drive_cache`.

The immutable cache contains18 uncompressed PNG tar shards and one compact
code/data archive,19archives total. Exact total including manifest:
**3,528,740,343 bytes**. Drive had3,775,234,632bytes free when preparation began;
expected remaining space246,494,289bytes. No existing Drive content is deleted.
Large pretrained encoders are not included because they do not fit this quota.

- All8964 organizer training PNGs, with original per-file SHA256 checks.
- Original train labels, label-free geometric tables, original folds, frozen
  fold0 SigLIP head, model cache configuration, and training source code.
- No OAuth material, all-data refit checkpoint, or test labels.

The manifest records archive sizes and SHA256; the code archive contains another
per-file manifest and all expected PNG hashes. The local full round trip restored
all19archives and checked all8964PNG hashes successfully; temporary validation
files were removed. See `single19_drive_roundtrip.log` and the three isolated
restore tests in `single19_drive_restore_tests.log`.

## Transfer and connection status

Upload completed successfully. Independent `rclone check` confirms **20 matching
files and zero MD5/size differences** (`single19_drive_remote_check.log`).
`READY.json` and hash-pinned `restore.py` were subsequently uploaded as two
additional helper files. Intermittent shared API rate limits caused retries,
but all required archives are now stored and verified.

The original Colab session `single19-aug` was terminated server-side before its
first full training epoch was collected. It never completed the Drive mount.
Replacement T4 session `single19-reuse` has successfully mounted the cache at
`/content/drive_cache` read-only (mount PID5958). Temporary remote token file was
removed, confirmed by `REMOTE_AUTH_REMOVED`; refresh credentials stayed local.
The token's OAuth rights are unchanged: folder root and read-only options
constrain the mount process. Native interactive authentication is unnecessary
for this session. See `single19_drive_attach_reuse2.log`.

Runtime restoration **completed successfully** at17:31:52MSK. All19archives
were copied to local disk with their SHA256 checked; the restorer verified the
bundle and every one of8964PNGs. Downloaded authoritative completion marker:
`outputs/single19_drive_restored_remote.json`. Manifest SHA256:
`a6f63f70f968d07d2071196b29129e0e2216d339d640ee88bced87446b99844e`.
See `single19_drive_remote_restore2.log` (`DRIVE_LOCAL_RESTORE_COMPLETE`).

The original fold0 metric+normal-reflection training pipeline has been freshly
dispatched from restored `/content/single19_aug`, workerPID7118. Foreground
kernel supervision is session24895; log `single19_colab_reuse_training_supervise.log`.
The pipeline installs dependencies, verifies existing images, runs its gradient
smoke, then trains threeepochs. A dispatched pipeline is not yet a measured
cloud result. No checkpoint from the lost VM was available for resume.

## Restore on a mounted session

`scripts/single19_drive_restore.py` restores from the mounted folder
`/content/drive/MyDrive/ai_challenge_main_stage/cache_v1` into a fresh local
`/content/single19_restored` directory. Upload that script to the VM, then run:

```python
import subprocess, sys
subprocess.run([
    sys.executable, '/content/single19_drive_restore.py',
    '--cache', '/content/drive/MyDrive/ai_challenge_main_stage/cache_v1',
    '--output', '/content/single19_restored',
], check=True)
```

It checks all archive bytes/hashes before extracting; rejects unsafe paths,
links, missing or corrupt files; verifies the extracted code and every PNG;
and writes `drive_restore_complete.json` only on success. Images should be read
from local `/content` during training. This avoids many small reads through Drive.
`--resume` is only for interrupted restoration and rejects a dispatched `job.pid`.

The cached runner retains the exact fold0 experiment. A future experiment must
explicitly select its own head/fold/source; caching all train images does not
authorize fitting supervised parameters on its evaluation fold.

## Reuse tooling

From the project root, `scripts/single19_drive_tools_stage.py --session NAME
--reuse-bundle` stages the already-hashed local rclone bundle. Execute
`scripts/single19_drive_tools_fuse3.py` on that session to install the isolated
FUSE3 helper. `scripts/single19_drive_attach.py --session NAME` starts the
read-only mount using existing local Drive access; the token must have at least
five minutes left. Once restored, training uses only local images. The mount
has no refresh token and is not a permanently authenticated Drive connection.
A fresh session repeats attachment; it does not re-upload the3.53GB cache.

Run the local-stage script in a normal remote Python process, or reset
`sys.argv` before executing it directly in a notebook kernel. Its defaults are
the rclone mount and `/content/single19_aug` output. Do not run it again over a
dispatched training directory.

Latest discovery run:146tests passed, including read-only access handling and
pinned manifest/path checks (`single19_tests_drive_latest.log`).

## Subsequent runtime loss

At17:36–17:38MSK, authoritative `colab sessions` returned **no active sessions
on server**, pruning the replacement handle. This is a second runtime loss,
after verified restoration and pipeline dispatch but before cloud OOF capture.
The supervisor was terminated locally only after server loss was confirmed.
All uploaded Drive archives remain the durable cache; the restored `/content`
copy belonged to the now-terminated VM. Do not report cloud training success.
The cause is under investigation before allocating another runtime.
See `single19_colab_reuse_sessions_current.log`.
