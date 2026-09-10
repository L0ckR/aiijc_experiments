import hashlib, json, subprocess, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT = Path(__file__).with_name("audit.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


class SyntheticCliTest(unittest.TestCase):
    def test_terminal_guard_then_complete_artifact_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, output = root / "report", root / "output"
            report.mkdir(); output.mkdir()
            runner = root / "runner.py"; runner.write_text("# pinned synthetic runner\n")
            pin = root / "pin.txt"; pin.write_text("input\n")
            manifest = {"parts": {"train": {"ids": ["known"]}, "calibration": {"ids": []}, "screen": {"ids": []}}}
            write_json(root / "manifest.json", manifest)
            pd.DataFrame({"item_id": ["known", "new-a", "new-b"]}).to_csv(root / "canonical.csv", index=False)

            points = np.arange(6, dtype=np.float32).reshape(2, 1, 3)
            points_dir = root / "new-points"; points_dir.mkdir(); np.save(points_dir / "points.npy", points)
            row_hashes = {item: hashlib.sha256(points[i].tobytes()).hexdigest() for i, item in enumerate(("new-a", "new-b"))}
            new_meta = {"status": "completed", "complete": True, "known16_exact": True, "label_columns_read": False,
                        "input_sha256": {"pin.txt": sha(pin)}, "rows": 2, "ids": ["new-a", "new-b"],
                        "config_sha256": "points-config", "source_sha256": "points-source", "sampler_sha256": "sampler",
                        "shape": [2, 1, 3], "dtype": "float32", "points_sha256": sha(points_dir / "points.npy"),
                        "point_row_sha256": row_hashes}
            write_json(points_dir / "complete.json", new_meta)
            write_json(root / "native.json", {})

            resource = root / "resource"; resource.mkdir()
            np.savez(resource / "known.npz", item_id=np.asarray("known"), local=np.ones((1, 2), np.float32))
            write_json(root / "resource-config.json", {"input_sha256": {}})
            resource_result = {"status": "passed", "labels_read": False,
                               "config_sha256": sha(root / "resource-config.json"), "input_sha256": {},
                               "rows": [{"item_id": "known"}], "artifacts": {"known.npz": sha(resource / "known.npz")}}
            write_json(resource / "results.json", resource_result)

            local = np.ones((2, 1, 2), np.float32); glob = np.ones((2, 2), np.float32)
            positions = np.ones((2, 1, 3), np.float32); mask = np.ones((2, 1), bool)
            for name, array in (("local", local), ("global", glob), ("positions", positions), ("mask", mask)):
                np.save(output / f"{name}.npy", array)
            pd.DataFrame({"item_id": ["new-a", "new-b"]}).to_csv(output / "ids.csv", index=False)

            config = {"report": "report", "output": "output", "manifest": "manifest.json", "canonical_train": "canonical.csv",
                      "target_ids": ["new-a", "new-b"], "new_complete": "new-points/complete.json",
                      "new_complete_sha256": sha(points_dir / "complete.json"), "new_points_config_sha256": "points-config",
                      "new_points_source_sha256": "points-source", "sampler_sha256": "sampler",
                      "native_manifest": "native.json", "converter_sha256": {}, "resource_output": "resource",
                      "input_sha256": {"pin.txt": sha(pin), "resource/results.json": sha(resource / "results.json"),
                                       "resource/known.npz": sha(resource / "known.npz")}}
            write_json(root / "config.json", config)
            spec = {"run_config": "config.json", "run_config_sha256": sha(root / "config.json"), "runner": "runner.py",
                    "runner_sha256": sha(runner), "resource_config": "resource-config.json", "canonical_rows": 3,
                    "known_partition_sizes": [1, 0, 0], "known_rows": 1, "known_replay_rows": 1, "expected_rows": 2,
                    "point_shape": [2, 1, 3], "output_shapes": {"local": [2, 1, 2], "global": [2, 2],
                    "positions": [2, 1, 3], "mask": [2, 1]},
                    "output_dtypes": {"local": "float32", "global": "float32", "positions": "float32", "mask": "bool"},
                    "diagnostic_norm_rtol": 1e-6, "diagnostic_norm_atol": 1e-5}
            audit_config = root / "audit-config.json"; write_json(audit_config, spec)
            command = [sys.executable, str(AUDIT), "--config", str(audit_config), "--root", str(root)]
            blocked = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("producer is not terminal", blocked.stderr)

            output_hashes = {path.name: sha(path) for path in output.iterdir()}
            result = {"status": "completed", "complete": True, "pid": 99999999, "rows": 2, "labels_read": False,
                      "known16_exact": True,
                      "config_sha256": sha(root / "config.json"), "source_sha256": config["input_sha256"],
                      "new_points_sha256": sha(points_dir / "points.npy"),
                      "new_points_complete_sha256": sha(points_dir / "complete.json"), "output_sha256": output_hashes,
                      "point_row_sha256": row_hashes,
                      "shape": {"local": [2, 1, 2], "global": [2, 2], "positions": [2, 1, 3], "mask": [2, 1]},
                      "dtype": {"local": "float32", "global": "float32", "positions": "float32", "mask": "bool"},
                      "row_diagnostics": [{"item_id": item, "local_norm": float(np.linalg.norm(local[i])),
                                           "global_norm": float(np.linalg.norm(glob[i]))} for i, item in enumerate(("new-a", "new-b"))]}
            write_json(report / "results.json", result); write_json(output / "complete.json", result)
            write_json(report / "known16_replay.json", {"status": "passed", "exact": True,
                                                         "rows": [{"item_id": "known", "maxabs": {"local": 0.0}}]})
            passed = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(json.loads((root / "results.json").read_text())["status"], "passed")

            # A replay claiming success with omitted fields must be rejected.
            write_json(report / "known16_replay.json", {"status": "passed", "exact": True,
                                                         "rows": [{"item_id": "known", "maxabs": {}}]})
            omitted = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(omitted.returncode, 0)
            self.assertIn("AssertionError", omitted.stderr)


if __name__ == "__main__":
    unittest.main()
