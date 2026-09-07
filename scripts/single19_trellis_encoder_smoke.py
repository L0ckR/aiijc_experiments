"""One CPU no-grad strict-load forward for the bounded TRELLIS encoder gate."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_trellis_isolated.encoder import SparseStructureEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/single19_trellis_encoder_smoke"
CHECKPOINT = ROOT / "data/pretrained/trellis/ss_enc_conv3d_16l8_fp16.safetensors"
EXPECTED_SHA = "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    if (OUT / "manifest.json").exists():
        raise FileExistsError(f"immutable report already exists: {OUT}")
    if CHECKPOINT.stat().st_size != 119068016 or sha(CHECKPOINT) != EXPECTED_SHA:
        raise RuntimeError("checkpoint size or SHA256 mismatch")
    source_manifest = json.loads((ROOT / "reports/single19_trellis_voxel_feasibility/manifest.json").read_text())
    item = source_manifest["records"][0]["item_id"]
    voxel_path = ROOT / "reports/single19_trellis_voxel_feasibility/voxels" / f"{item}.npz"
    with np.load(voxel_path, allow_pickle=False) as data:
        occupancy = data["occupancy"]
    if occupancy.shape != (64, 64, 64) or occupancy.dtype != np.uint8:
        raise RuntimeError("prepared input is not a uint8 64^3 occupancy")
    torch.set_num_threads(1)
    model = SparseStructureEncoder(in_channels=1, latent_channels=8, num_res_blocks=2,
                                   num_res_blocks_middle=2, channels=[32, 128, 512], use_fp16=True).cpu().eval()
    expected_keys = set(model.state_dict())
    started_rss, loaded_before = rss_mib(), time.perf_counter()
    state = load_file(str(CHECKPOINT), device="cpu")
    state_keys = set(state)
    if len(state) != 74 or state_keys != expected_keys:
        raise RuntimeError(f"strict key gate failed: checkpoint={len(state)}, model={len(expected_keys)}, missing={sorted(expected_keys-state_keys)}, unexpected={sorted(state_keys-expected_keys)}")
    shape_mismatch = {key: [list(state[key].shape), list(model.state_dict()[key].shape)]
                      for key in state if state[key].shape != model.state_dict()[key].shape}
    if shape_mismatch:
        raise RuntimeError(f"strict shape gate failed: {shape_mismatch}")
    model.load_state_dict(state, strict=True)
    load_seconds, after_load_rss = time.perf_counter() - loaded_before, rss_mib()
    x = torch.from_numpy(occupancy[None, None].astype(np.float32, copy=False))
    with torch.no_grad():
        before = time.perf_counter(); first, mean, logvar = model(x, sample_posterior=False, return_raw=True)
        first_seconds = time.perf_counter() - before
        before = time.perf_counter(); second = model(x, sample_posterior=False)
        repeat_seconds = time.perf_counter() - before
    exact = bool(torch.equal(first, second))
    report = {
        "decision": "GO_CPU_ENCODER_FORWARD_ONLY" if exact and bool(torch.isfinite(first).all()) else "NO_GO_CPU_ENCODER_FORWARD",
        "scope": "One real prepared occupancy, one CPU encoder, no_grad posterior mean only; no GPU, decoder, full cache, or training.",
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "bytes": CHECKPOINT.stat().st_size, "sha256": sha(CHECKPOINT), "tensors": len(state), "strict_keys": True, "strict_shapes": True},
        "source": {"commit": "442aa1e1afb9014e80681d3bf604e8d728a86ee7", "model": "SparseStructureEncoder", "isolated_helpers": ["norm.py", "utils.py"]},
        "input": {"item_id": item, "npz_sha256": source_manifest["records"][0]["npz_sha256"], "shape": list(x.shape), "dtype": str(x.dtype), "occupied_voxels": int(occupancy.sum())},
        "output": {"shape": list(first.shape), "dtype": str(first.dtype), "finite": bool(torch.isfinite(first).all()), "posterior_mean_sha256": hashlib.sha256(first.numpy().tobytes()).hexdigest(), "mean_equals_return": bool(torch.equal(first, mean)), "logvar_finite": bool(torch.isfinite(logvar).all()), "repeat_exact": exact},
        "timing": {"strict_load_seconds": load_seconds, "first_forward_seconds": first_seconds, "repeat_forward_seconds": repeat_seconds},
        "rss_mib": {"start": started_rss, "after_load": after_load_rss, "peak": rss_mib()},
        "cpu_threads": 1,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "README.md").write_text("# TRELLIS SparseStructureEncoder CPU smoke\n\n"
        f"**{report['decision']}**. Strictly loaded all 74 checkpoint tensors and ran deterministic posterior mean on one real 64³ occupancy. "
        f"First forward: {first_seconds:.2f}s; peak RSS: {report['rss_mib']['peak']:.1f} MiB.\n\n"
        "Bounded result only: it does not establish GPU readiness, decoder behavior, cache feasibility, or classifier quality.\n")


if __name__ == "__main__":
    main()
