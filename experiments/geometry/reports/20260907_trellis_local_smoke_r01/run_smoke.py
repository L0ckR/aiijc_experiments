"""Prepared-only T4 gate. Invoke under ``timeout 300s`` in a fresh Colab cell."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

OUT = Path(__file__).resolve().parent
ROOT = Path.cwd() / "reports/single19_trellis_colab_smoke_package"
sys.path.insert(0, str(ROOT / "source"))
from encoder import SparseStructureEncoder

DEADLINE_SECONDS = 300
MIN_FREE_BYTES = int(4.5 * 2**30)
CHECKPOINT = ROOT / "checkpoint/ss_enc_conv3d_16l8_fp16.safetensors"
VOXEL = ROOT / "input/occupancy.npz"
EXPECTED_SHA = "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d"


def require_time(start: float, stage: str) -> None:
    if time.monotonic() - start >= DEADLINE_SECONDS:
        raise TimeoutError(f"five-minute kernel deadline reached after {stage}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: no CPU fallback is permitted")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "4070" not in name.upper():
        raise RuntimeError(f"expected RTX 4070, got {name!r}")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError(f"T4 free memory gate failed: {free_bytes / 2**30:.2f} GiB < 4.50 GiB")
    if CHECKPOINT.stat().st_size != 119068016 or sha256(CHECKPOINT) != EXPECTED_SHA:
        raise RuntimeError("pinned checkpoint size/SHA256 gate failed")
    require_time(start, "checkpoint verification")
    with np.load(VOXEL, allow_pickle=False) as data:
        occupancy = data["occupancy"]
    if occupancy.dtype != np.uint8 or occupancy.shape != (64, 64, 64):
        raise RuntimeError("expected exactly one uint8 64^3 prepared surface occupancy")
    model = SparseStructureEncoder(1, 8, 2, [32, 128, 512], num_res_blocks_middle=2, use_fp16=True).eval()
    state = load_file(str(CHECKPOINT), device="cpu")
    expected = model.state_dict()
    if len(state) != 74 or set(state) != set(expected):
        raise RuntimeError("strict 74-tensor key gate failed")
    if any(state[key].shape != expected[key].shape for key in state):
        raise RuntimeError("strict tensor-shape gate failed")
    model.load_state_dict(state, strict=True)
    require_time(start, "strict load")
    x = torch.from_numpy(occupancy[None, None].astype(np.float32, copy=False)).to(device)
    model = model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        first_start = time.perf_counter()
        first, mean, logvar = model(x, sample_posterior=False, return_raw=True)
        torch.cuda.synchronize(device)
        first_seconds = time.perf_counter() - first_start
        require_time(start, "first forward")
        repeat_start = time.perf_counter()
        second = model(x, sample_posterior=False)
        torch.cuda.synchronize(device)
        repeat_seconds = time.perf_counter() - repeat_start
        require_time(start, "repeat forward")
    result = {
        "decision": "GO_GPU_ENCODER_ONLY_SMOKE",
        "device": name, "free_bytes_at_gate": free_bytes, "total_bytes": total_bytes,
        "checkpoint_sha256": EXPECTED_SHA, "strict_tensors": 74,
        "input_shape": list(x.shape), "output_shape": list(first.shape), "output_dtype": str(first.dtype),
        "finite": bool(torch.isfinite(first).all()), "logvar_finite": bool(torch.isfinite(logvar).all()),
        "mean_equals_return": bool(torch.equal(first, mean)), "repeat_exact": bool(torch.equal(first, second)),
        "posterior_mean_sha256": hashlib.sha256(first.detach().cpu().numpy().tobytes()).hexdigest(),
        "first_seconds": first_seconds, "repeat_seconds": repeat_seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device), "elapsed_seconds": time.monotonic() - start,
        "scope": "encoder posterior mean only; no decoder, full cache, training, watcher, or remote dispatch",
    }
    if not (result["finite"] and result["logvar_finite"] and result["mean_equals_return"] and result["repeat_exact"]):
        result["decision"] = "NO_GO_GPU_ENCODER_ONLY_SMOKE"
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
