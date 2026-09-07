import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import reproduce_final


class FinalReplayTests(unittest.TestCase):
    def test_full_replay_uses_isolated_raw_sources_and_preserves_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "outputs/fp32_replay").mkdir(parents=True)
            config_path = root / "outputs/fp32_replay/ensemble.json"
            original = '{"weights": [1], "thresholds": {}}'
            config_path.write_text(original)
            reference = b"item_id,quality\na,1\n"
            (root / "outputs/fp32_replay/submission.csv").write_bytes(reference)
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                if command[1] == "scripts/predict_runB_blend.py":
                    (root / "outputs/submission_reproduced.csv").write_bytes(reference)

            with patch.object(reproduce_final, "ROOT", root), patch(
                "sys.argv", ["reproduce_final.py"]
            ), patch.object(reproduce_final.subprocess, "run", side_effect=fake_run):
                reproduce_final.main()
                with self.assertRaises(FileExistsError):
                    reproduce_final.main()
            predictors = [c for c in calls if c[1] == "scripts/predict.py"]
            self.assertEqual(len(predictors), 3)
            for command in predictors:
                self.assertIn("--disable-tf32", command)
                destination = command[command.index("--raw-probabilities-dir") + 1]
                self.assertTrue(Path(destination).is_relative_to(root / "outputs/final_replay"))
            recipe = json.loads((root / "outputs/final_replay/ensemble.json").read_text())
            self.assertEqual(len(recipe["test_sources"]), 4)
            self.assertTrue(all(Path(p).is_relative_to(root / "outputs/final_replay")
                                for p in recipe["test_sources"]))
            self.assertEqual(config_path.read_text(), original)
