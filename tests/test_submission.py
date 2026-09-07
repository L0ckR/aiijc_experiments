import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import SUBMISSION_COLUMNS, TARGET_COLUMNS


class SubmissionTests(unittest.TestCase):
    def test_platform_schema_and_legacy_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test").mkdir()
            (root / "test" / "object.png").touch()
            # Data-root detection requires a training table.
            pd.DataFrame(columns=["item_id", *TARGET_COLUMNS]).to_csv(root / "train.csv", index=False)
            frame = pd.DataFrame([["object", *([0] * 11)]],
                                 columns=["item_id", *SUBMISSION_COLUMNS])
            path = root / "submission.csv"
            script = Path(__file__).resolve().parents[1] / "scripts/validate_submission.py"
            for columns, valid in ((SUBMISSION_COLUMNS, True), (TARGET_COLUMNS, False)):
                frame.columns = ["item_id", *columns]
                frame.to_csv(path, index=False)
                result = subprocess.run([sys.executable, str(script), str(path),
                                         "--data", str(root)], capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, valid, result.stderr)
