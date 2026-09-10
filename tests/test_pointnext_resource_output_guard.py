"""Existing resource evidence must survive accidental relaunches, before imports/GPU."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ResourceOutputGuardTest(unittest.TestCase):
    def test_nonempty_output_is_preserved_without_runtime_initialization(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            output = folder / "output"
            output.mkdir()
            evidence = output / "existing.npz"
            evidence.write_bytes(b"preserved resource evidence")
            config = folder / "config.json"
            # Missing runtime fields deliberately prove refusal precedes initialization.
            config.write_text(json.dumps({"output": str(output)}))
            result = subprocess.run(
                [sys.executable, "scripts/probe_pointnext_native_gpu_r01.py", "--config", str(config)],
                cwd=root, capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing overwrite", result.stderr)
            self.assertEqual(evidence.read_bytes(), b"preserved resource evidence")
            self.assertEqual([p.name for p in output.iterdir()], ["existing.npz"])


if __name__ == "__main__":
    unittest.main()
