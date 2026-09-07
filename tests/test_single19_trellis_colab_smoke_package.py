import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "reports/single19_trellis_colab_smoke_package"


def test_prepared_colab_package_is_pinned_and_not_run():
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    assert manifest["status"] == "PREPARED_NOT_RUN"
    assert manifest["priority"] == "next_after_EVA_only"
    assert manifest["remote_calls"] is False and manifest["watcher"] is False
    for section in ("checkpoint", "source", "input"):
        path = PACKAGE / manifest[section]["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[section]["sha256"]
    runner = PACKAGE / manifest["execution_gate"]["runner"]["path"]
    assert hashlib.sha256(runner.read_bytes()).hexdigest() == manifest["execution_gate"]["runner"]["sha256"]
    assert manifest["execution_gate"]["device"] == "T4 only"
    assert manifest["execution_gate"]["minimum_free_gib"] == 4.5
    assert manifest["execution_gate"]["kernel_deadline_seconds"] == 300
    assert not (PACKAGE / "colab_smoke_result.json").exists()
