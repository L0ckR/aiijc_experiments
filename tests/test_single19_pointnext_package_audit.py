import json
from pathlib import Path


def test_pointnext_archive_audit_is_fail_closed():
    root = Path(__file__).resolve().parents[1]
    result = json.loads((root / "reports/single19_pointnext_colab_package_audit/manifest.json").read_text())
    assert result["decision"] == "NO_GO_PACKAGE_PLAN_MISMATCH"
    assert {gap["id"] for gap in result["gaps"]} == {"missing_noisy_advance_ap", "missing_shared_lease_and_priority"}
    assert result["archive"]["executed"] is False
