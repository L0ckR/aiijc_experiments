"""One-sample Point-SAM encoder smoke. Inert unless --execute is supplied.

This runner is deliberately a fresh-session program: it acquires the shared
lease before any network action, obtains the pinned source tree and its two
pinned native submodules, builds locally validated wheels, and then downloads
only the author checkpoint.  It never constructs PointCloudSAM or a decoder.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CANONICAL_LEASE = Path("/content/reports/single19_gpu_start.lease")
CANONICAL_PROOF = Path("/content/reports/single19_gpu_priority.proof.json")
CANONICAL_SIGNATURE = Path("/content/reports/single19_gpu_priority.proof.ed25519")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(command, *, cwd=None, timeout=120, capture=False):
    return subprocess.run(command, cwd=cwd, check=True, timeout=timeout,
                          text=True, stdout=subprocess.PIPE if capture else None)


def fail(message):
    raise RuntimeError("FAIL_CLOSED: " + message)


def verify_package(manifest):
    expected = manifest["package_sha256"]
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    if actual != set(expected) | {"manifest.json"}:
        fail("package inventory differs from immutable manifest")
    for name, digest in expected.items():
        target = ROOT / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or
                target.is_symlink() or not target.resolve().is_relative_to(ROOT) or
                sha256(target) != digest):
            fail("package artifact hash/path mismatch: " + name)


def verify_trusted_binding(proof_path, signature_path, manifest):
    """A self-declared JSON cannot advance the queue: require its key signature."""
    if not proof_path.is_file() or proof_path.is_symlink() or not signature_path.is_file() or signature_path.is_symlink():
        fail("canonical signed priority proof and detached signature are required")
    public_key = ROOT / "trusted_priority_ed25519_public.pem"
    checked = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(public_key),
                              "-rawin", "-in", str(proof_path), "-sigfile", str(signature_path)],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if checked.returncode != 0:
        fail("priority proof signature does not bind to the pinned trusted key")
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    binding = manifest["trusted_priority_binding"]
    provenance = manifest["secure_provenance"]
    if (proof.get("schema") != "single19.gpu.priority.v2" or
            proof.get("binding") != binding or proof.get("next_candidate") != "Point-SAM-v2" or
            proof.get("secure_provenance") != provenance):
        fail("signed proof identity/status/artifact binding mismatch")


def verify_priority_and_lock(lease_path, proof_path, signature_path, manifest):
    if lease_path != CANONICAL_LEASE or proof_path != CANONICAL_PROOF or signature_path != CANONICAL_SIGNATURE:
        fail("only canonical /content/reports lease, proof, and signature paths are accepted")
    if not lease_path.is_file() or lease_path.is_symlink():
        fail("canonical shared lease is unavailable")
    verify_trusted_binding(proof_path, signature_path, manifest)
    handle = lease_path.open("r+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        fail("shared GPU lease is busy")
    return handle


def git_head(path, expected, label):
    if not (path / ".git").exists():
        fail(label + " source is not a git checkout")
    head = run(["git", "rev-parse", "HEAD"], cwd=path, capture=True).stdout.strip()
    dirty = run(["git", "status", "--porcelain"], cwd=path, capture=True).stdout.strip()
    if head != expected or dirty:
        fail(label + " revision is not the pinned clean commit")


def source_checkout(work, pins):
    source = work / "Point-SAM"
    run(["git", "clone", "--no-checkout", pins["pointsam"]["url"], str(source)], timeout=120)
    run(["git", "checkout", "--detach", pins["pointsam"]["commit"]], cwd=source, timeout=90)
    run(["git", "submodule", "update", "--init", "--recursive"], cwd=source, timeout=180)
    git_head(source, pins["pointsam"]["commit"], "Point-SAM")
    for name in ("torkit3d", "apex"):
        native = source / pins[name]["relative_path"]
        git_head(native, pins[name]["commit"], name)
    for relative, expected in pins["pointsam"]["source_sha256"].items():
        if sha256(source / relative) != expected:
            fail("Point-SAM source file differs: " + relative)
    if sha256(source / pins["torkit3d"]["semantic_file"]) != pins["torkit3d"]["semantic_sha256"]:
        fail("torkit3d FPS semantic file differs")
    return source


def build_native_wheels(source, work, pins):
    wheels = work / "wheels"; wheels.mkdir()
    for name in ("torkit3d", "apex"):
        native = source / pins[name]["relative_path"]
        run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
             "--wheel-dir", str(wheels), str(native)], timeout=150)
    artifacts = sorted(wheels.glob("*.whl"))
    if len(artifacts) != 2:
        fail("exactly two locally built native wheels required")
    # Install only wheel artifacts tied to the clean pinned source commits.
    run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", *map(str, artifacts)], timeout=120)
    import apex  # noqa: F401
    import torkit3d
    from torkit3d import _C  # noqa: F401
    return {wheel.name: sha256(wheel) for wheel in artifacts}


def validate_native_semantics():
    """Reject a compiled extension which imports but does not meet source semantics."""
    import torch
    from torkit3d.ops.sample_farthest_points import sample_farthest_points
    from apex.normalization import FusedLayerNorm
    points = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]]], device="cuda")
    first = sample_farthest_points(points, 3); second = sample_farthest_points(points, 3)
    if first.shape != (1, 3) or first.dtype != torch.int64 or not torch.equal(first, second) or int(first.min()) < 0 or int(first.max()) >= 4:
        fail("native torkit3d FPS shape/index/repeat semantics mismatch")
    reference = torch.nn.LayerNorm(4).cuda(); fused = FusedLayerNorm(4).cuda()
    fused.load_state_dict(reference.state_dict(), strict=True)
    x = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4)
    if not torch.allclose(fused(x), reference(x), rtol=1e-5, atol=1e-6):
        fail("native Apex FusedLayerNorm numerical semantics mismatch")


def install_and_verify_runtime(pins):
    """Install the exact declared Python dependencies before native builds."""
    if sys.version_info[:2] != tuple(map(int, pins["python"].split("."))):
        fail("exact CPython runtime pin is unavailable")
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
         "--only-binary=:all:", "--index-url", "https://download.pytorch.org/whl/cu124",
         f"torch=={pins['torch']}", f"torchvision=={pins['torchvision']}"], timeout=120)
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
         "--only-binary=:all:", f"timm=={pins['timm']}", f"safetensors=={pins['safetensors']}",
         f"numpy=={pins['numpy']}"], timeout=90)
    import importlib.metadata as metadata
    for package in ("torch", "torchvision", "timm", "safetensors", "numpy"):
        wanted = pins[package]
        if metadata.version(package) != wanted:
            fail("runtime dependency version mismatch: " + package)


def deterministic_surface(vertices, faces, count=10000):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        fail("raw AIC mesh shape is invalid")
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) * .5
    if not np.isfinite(areas).all() or not (areas > 0).any():
        fail("raw AIC mesh has no valid triangle area")
    rng = np.random.default_rng(20260907)
    choice = rng.choice(len(triangles), count, replace=True, p=areas / areas.sum())
    uv = rng.random((count, 2), dtype=np.float32); uv.sort(axis=1)
    a, b, c = triangles[choice, 0], triangles[choice, 1], triangles[choice, 2]
    xyz = a * (1 - uv[:, 1:2]) + b * (uv[:, 1:2] - uv[:, :1]) + c * uv[:, :1]
    # The documented AIC adapter supplies neutral RGB, never normals.
    points = np.concatenate([xyz, np.full((count, 3), .4, np.float32)], axis=1).astype(np.float32)
    if not np.isfinite(points).all():
        fail("nonfinite preprocessed point cloud")
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--lease", type=Path)
    parser.add_argument("--priority-proof", type=Path)
    parser.add_argument("--priority-signature", type=Path)
    parser.add_argument("--work", type=Path, default=Path("/content/single19_pointsam_v2"))
    args = parser.parse_args()
    if not args.execute:
        print("PREPARED_NOT_DISPATCHED")
        return
    if args.lease is None or args.priority_proof is None or args.priority_signature is None:
        fail("--lease, --priority-proof, and --priority-signature are mandatory for execution")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    verify_package(manifest)
    lease = verify_priority_and_lock(args.lease, args.priority_proof, args.priority_signature, manifest)
    try:
        # A shorter internal alarm complements the mandatory external `timeout 300s`.
        signal.signal(signal.SIGALRM, lambda *_: fail("285-second internal deadline exceeded"))
        signal.alarm(285)
        pins = json.loads((ROOT / "runtime_pins.json").read_text())
        install_and_verify_runtime(pins)
        import torch
        if (not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper() or
                torch.cuda.mem_get_info()[0] < manifest["gates"]["free_gib"] * 2**30):
            fail("dedicated T4 with required free memory is unavailable")
        if args.work.exists() or args.work.is_symlink() or args.work.parent != Path("/content"):
            fail("fresh /content work directory required")
        args.work.mkdir(); source = source_checkout(args.work, manifest["source_pins"])
        wheel_hashes = build_native_wheels(source, args.work, manifest["source_pins"])
        validate_native_semantics()
        checkpoint = args.work / "model.safetensors"
        ck = manifest["checkpoint"]
        run(["curl", "--fail", "--location", "--retry", "0", "--output", str(checkpoint), ck["url"]], timeout=180)
        if checkpoint.stat().st_size != ck["bytes"] or sha256(checkpoint) != ck["sha256"]:
            fail("author checkpoint size/SHA mismatch")
        sys.path.insert(0, str(source))
        import torch.nn as nn
        import timm
        from safetensors.torch import load_file
        from pc_sam.model.pc_encoder import PatchEmbed, PointCloudEncoder
        from apex.normalization import FusedLayerNorm
        def replace_ln(module):
            for name, child in module.named_children():
                if isinstance(child, nn.LayerNorm):
                    module.register_module(name, FusedLayerNorm(child.normalized_shape, child.eps, child.elementwise_affine))
                else:
                    replace_ln(child)
        config = source / "configs/model/default.yaml"
        expected_cfg = ROOT / "source_pins/configs__model__default.yaml"
        if sha256(config) != sha256(expected_cfg) or "num_patches: 1024" not in config.read_text() or "patch_size: 256" not in config.read_text():
            fail("only source config 1024x256 is allowed; README override is ambiguous")
        transformer = timm.create_model("eva02_large_patch14_448", pretrained=False); replace_ln(transformer)
        encoder = PointCloudEncoder(PatchEmbed(6, 512, 1024, 256), transformer, 256).eval().cuda()
        state = load_file(str(checkpoint), device="cpu")
        subset = {key.removeprefix("pc_encoder."): value for key, value in state.items() if key.startswith("pc_encoder.")}
        if len(subset) != 484:
            fail("expected exactly 484 pc_encoder tensors")
        encoder.load_state_dict(subset, strict=True)
        with np.load(ROOT / "input_raw_mesh.npz", allow_pickle=False) as raw:
            points = deterministic_surface(raw["vertices"], raw["faces"])
        x = torch.from_numpy(points).unsqueeze(0).cuda()
        torch.cuda.reset_peak_memory_stats(); torch.manual_seed(20260907)
        with torch.inference_mode(): first, _ = encoder(x[..., :3], x)
        torch.cuda.synchronize(); torch.manual_seed(20260907)
        with torch.inference_mode(): second, _ = encoder(x[..., :3], x)
        torch.cuda.synchronize()
        if tuple(first.shape) != (1, 1024, 256) or not torch.isfinite(first).all() or not torch.equal(first, second):
            fail("encoder shape, finite, or exact-repeat check failed")
        peak = torch.cuda.max_memory_allocated()
        if peak > manifest["gates"]["max_peak_gib"] * 2**30:
            fail("encoder peak-memory cap exceeded")
        result = {"shape": list(first.shape), "finite": True, "repeat_exact": True,
                  "peak_allocated_bytes": peak, "native_wheel_sha256": wheel_hashes,
                  "elapsed_seconds": time.monotonic(), "decoder_constructed": False}
        (args.work / "result.json").write_text(json.dumps(result, indent=2))
    finally:
        lease.close()


if __name__ == "__main__":
    main()
