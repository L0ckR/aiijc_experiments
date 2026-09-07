import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from scripts.single19_colab_supervise import safe_progress, main


class ProgressTests(unittest.TestCase):
    def test_transport_credential_redacted(self):
        line = 'error /path?colab-runtime-proxy-token=secret&content=1\n'
        self.assertEqual(safe_progress(line), 'error /path?colab-runtime-proxy-token=REDACTED&content=1\n')

    def test_training_progress_preserved(self):
        line = 'epoch=1 step=100/5961 loss=0.27\n'
        self.assertEqual(safe_progress(line), line)

    def test_existing_dispatch_prevents_second_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'drive_restore_complete.json').write_text('{"complete":true}')
            (root / 'job.pid').write_text('123')
            with patch('scripts.single19_colab_supervise.subprocess.Popen') as launch:
                with self.assertRaises(FileExistsError):
                    main(root)
                launch.assert_not_called()
