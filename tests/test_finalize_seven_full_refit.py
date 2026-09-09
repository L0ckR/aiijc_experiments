import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.finalize_seven_full_refit import main


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


class FinalizerTests(unittest.TestCase):
 def test_failed_upstream_is_terminal_before_any_command(self):
    tmp_path=Path(tempfile.mkdtemp()); report = tmp_path / "report"; report.mkdir()
    common = tmp_path / "common.json"; config = tmp_path / "finalizer.json"
    _write(common, {"report": str(report), "sources": [f"s{i}" for i in range(7)]})
    _write(config, {"common_config": str(common), "input_sha256": {}, "maximum_wait_seconds": 1})
    _write(report / "gpu_queue_status.json", {"status": "failed"})
    with self.assertRaisesRegex(RuntimeError, "upstream lane failed"): main(config)
    state = json.loads((report / "finalizer_status.json").read_text())
    self.assertEqual((state["status"],state["commands"]),("failed",[]))


 def test_zero_exit_without_submission_cannot_complete(self):
    tmp_path=Path(tempfile.mkdtemp()); report = tmp_path / "report"; report.mkdir()
    sources = [f"s{i}" for i in range(7)]
    for source in sources:
        _write(report / "independent_audits" / f"full_{source}" / "replay.json", {})
    meta = report / "meta_fit" / "meta.joblib"; meta.parent.mkdir(); meta.write_bytes(b"meta")
    meta_config = report / "meta_config.json"; meta_config.write_text("{}\n")
    def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    _write(report / "meta_fit" / "results.json", {"meta_sha256": digest(meta), "config_sha256": digest(meta_config)})
    common = tmp_path / "common.json"; config = tmp_path / "finalizer.json"; template = tmp_path / "template.csv"
    template.write_text("item_id\n")
    _write(common, {"report": str(report), "sources": sources, "data_root": "unused", "test_ids": "unused",
                    "expected_test_rows": 669, "expected_train_rows": 8964})
    _write(config, {"common_config": str(common), "input_sha256": {}, "maximum_wait_seconds": 1,
                    "package_runner": "package.py", "export_runner": "export.py", "audit_runner": "audit.py",
                    "template": str(template)})
    class SuccessfulProcess:
        pid = 1
        def __init__(self, command, **kwargs):
            if "package.py" in command: (report / "test_source_package.npz").write_bytes(b"package")
        def wait(self): return 0
    with patch("scripts.finalize_seven_full_refit.subprocess.Popen", SuccessfulProcess):
        with self.assertRaises((FileNotFoundError, OSError)): main(config)
    self.assertEqual(json.loads((report / "finalizer_status.json").read_text())["status"],"failed")
    self.assertFalse((report / "results.json").exists())

if __name__ == "__main__": unittest.main()
