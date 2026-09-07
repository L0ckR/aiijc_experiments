import json
from pathlib import Path


def test_inventory_gate_is_read_only_no_go_when_no_candidate_is_new():
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "reports/single19_new_3d_candidate_inventory_gate/manifest.json").read_text())
    assert result["decision"] == "NO_GO_NO_UNTESTED_ELIGIBLE_LOCAL_PRETRAINED_3D_CANDIDATE"
    assert result["selected_candidate"] is None
    assert len(result["records"]) == 5
    assert all(row["bytes"] > 0 and len(row["sha256"]) == 64 for row in result["records"])
