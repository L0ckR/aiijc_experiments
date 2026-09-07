"""Download and safely unpack the organizer archive into data/.

Expected post-extraction layout: data/train.csv, data/train/<item_id>.png/.npz,
and data/test/<item_id>.png/.npz. If an archive adds one top-level directory,
move its contents into data/ before training.
"""
from __future__ import annotations
import argparse, subprocess, tarfile
from pathlib import Path

URL = "https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar"
TEST_PREFIX_BYTES = 1746839040  # End of all 1338 test members in this organizer TAR.


def extract_test_prefix(archive, out):
    counts = {".png": 0, ".npz": 0}
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if member.offset >= TEST_PREFIX_BYTES: break
            if not member.isfile() or not member.name.startswith("AIC_data/test/"): continue
            if not (out / member.name).resolve().is_relative_to(out.resolve()):
                raise RuntimeError(f"Unsafe path: {member.name}")
            suffix = Path(member.name).suffix
            if suffix in counts:
                tar.extract(member, out, filter="data")
                counts[suffix] += 1
    if counts != {".png": 669, ".npz": 669}:
        raise RuntimeError(f"Unexpected organizer archive layout: {counts}")
    print(f"Extracted complete test split: {counts}")

def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default="data")
    p.add_argument("--test-only", action="store_true", help="Download the known organizer TAR test prefix only")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); archive = out / "AIC_data.tar"
    if args.test_only:
        if not archive.exists() or archive.stat().st_size < TEST_PREFIX_BYTES:
            archive = out / "AIC_test_prefix.tar"
            if not archive.exists() or archive.stat().st_size != TEST_PREFIX_BYTES:
                subprocess.run(["curl", "-L", "--fail", "--retry", "8", "--range", f"0-{TEST_PREFIX_BYTES-1}",
                                "--output", str(archive), URL], check=True)
            if archive.stat().st_size != TEST_PREFIX_BYTES:
                raise RuntimeError("Server did not return the expected test archive byte range")
        extract_test_prefix(archive, out)
        return
    subprocess.run(["curl", "-L", "--fail", "--retry", "8", "--continue-at", "-", "--output", str(archive), URL], check=True)
    with tarfile.open(archive) as tar:
        base = out.resolve()
        for member in tar.getmembers():
            if not (base / member.name).resolve().is_relative_to(base): raise RuntimeError(f"Unsafe path: {member.name}")
            if member.issym() or member.islnk(): raise RuntimeError(f"Links are not allowed: {member.name}")
        tar.extractall(out)
    print(f"Extracted {archive} to {out}")
if __name__ == "__main__": main()
