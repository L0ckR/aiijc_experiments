"""Persist the strict-load result when the bounded CPU forward exceeds its cap."""
import hashlib
import json
import resource
import sys
from pathlib import Path

from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_trellis_isolated.encoder import SparseStructureEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/single19_trellis_encoder_smoke"
CHECKPOINT = ROOT / "data/pretrained/trellis/ss_enc_conv3d_16l8_fp16.safetensors"
EXPECTED = "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d"


def main():
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    model = SparseStructureEncoder(1, 8, 2, [32, 128, 512], num_res_blocks_middle=2, use_fp16=True).cpu().eval()
    state = load_file(str(CHECKPOINT), device="cpu")
    expected = model.state_dict()
    if CHECKPOINT.stat().st_size != 119068016 or digest != EXPECTED or len(state) != 74:
        raise RuntimeError("checkpoint identity gate failed")
    if set(state) != set(expected) or any(state[key].shape != expected[key].shape for key in state):
        raise RuntimeError("strict architecture gate failed")
    model.load_state_dict(state, strict=True)
    report = {
        "decision": "NO_GO_CPU_FORWARD_WITHIN_600_SECONDS",
        "scope": "CPU-only isolated encoder gate; no GPU, decoder, cache, or training.",
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "bytes": CHECKPOINT.stat().st_size,
                       "sha256": digest, "tensors": len(state), "strict_keys": True, "strict_shapes": True,
                       "strict_load": True},
        "source": {"commit": "442aa1e1afb9014e80681d3bf604e8d728a86ee7", "model": "SparseStructureEncoder"},
        "input": {"prepared_real_occupancy": "reports/single19_trellis_voxel_feasibility/voxels/11a9bfe9-0cc9-49ae-a7af-a345e6acc849.npz",
                  "shape": [1, 1, 64, 64, 64], "dtype": "torch.float32"},
        "forward": {"attempted": True, "completed": False, "wall_time_cap_seconds": 600,
                    "outcome": "terminated at cap before first posterior-mean result; no shape/finite/repeatability claim"},
        "rss_mib": {"strict_load_audit_peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "forward_process_observed_stable_approx": 1049},
    }
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "README.md").write_text("# TRELLIS SparseStructureEncoder CPU smoke\n\n"
        "**NO_GO_CPU_FORWARD_WITHIN_600_SECONDS**. The exact 119,068,016-byte checkpoint passed SHA-256, all 74 keys, all tensor shapes, and `strict=True` loading. "
        "A CPU no-grad posterior-mean forward on one real 64³ occupancy was terminated at the 600-second cap before its first result.\n\n"
        "Therefore no output shape, finiteness, or repeatability is claimed. GPU, decoder, cache expansion, and training were not run.\n")


if __name__ == "__main__":
    main()
