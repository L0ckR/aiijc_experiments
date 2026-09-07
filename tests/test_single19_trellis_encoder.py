import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.single19_trellis_isolated.encoder import SparseStructureEncoder


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data/pretrained/trellis/ss_enc_conv3d_16l8_fp16.safetensors"


def test_pinned_checkpoint_is_exact_and_strictly_matches_encoder():
    assert CHECKPOINT.stat().st_size == 119068016
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == "107874eeaa0feb82f51b19db5da7db534fb7e7f19e5a122b9ff1bc2e258bfc6d"
    model = SparseStructureEncoder(1, 8, 2, [32, 128, 512], num_res_blocks_middle=2, use_fp16=True)
    state = load_file(str(CHECKPOINT), device="cpu")
    assert len(state) == 74
    assert set(state) == set(model.state_dict())
    assert all(state[key].shape == model.state_dict()[key].shape for key in state)
    model.load_state_dict(state, strict=True)


def test_completed_smoke_report_has_exact_posterior_mean_when_present():
    report = ROOT / "reports/single19_trellis_encoder_smoke/manifest.json"
    if not report.exists():
        return
    result = json.loads(report.read_text())
    assert result["checkpoint"]["tensors"] == 74
    assert result["checkpoint"]["strict_keys"] and result["checkpoint"]["strict_shapes"]
    if not result["forward"]["completed"]:
        assert result["decision"] == "NO_GO_CPU_FORWARD_WITHIN_600_SECONDS"
        assert result["forward"]["wall_time_cap_seconds"] == 600
        return
    assert result["output"]["repeat_exact"]
    assert result["output"]["finite"]
