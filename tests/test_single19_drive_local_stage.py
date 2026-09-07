import tempfile
import unittest
from pathlib import Path
from scripts.single19_drive_local_stage import checked_name, stage


class DriveLocalStageTests(unittest.TestCase):
    def test_rejects_path_escape(self):
        for name in ('../secret', '/secret', '..', 'a\\b', ''):
            with self.assertRaises(ValueError):
                checked_name(name)

    def test_rejects_changed_manifest_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / 'manifest.json').write_text('{"archives": []}')
            output = source / 'restored'
            with self.assertRaises(ValueError):
                stage(source, output)
            self.assertFalse(output.exists())
