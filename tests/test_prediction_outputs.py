import tempfile
import unittest
from pathlib import Path
from scripts.predict import raw_output_directory


class PredictionOutputsTests(unittest.TestCase):
    def test_override_does_not_modify_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / 'models'
            models.mkdir()
            sentinel = models / 'test_image_probabilities.csv'
            sentinel.write_text('original')
            output = raw_output_directory(models, root / 'isolated/raw')
            self.assertEqual(output, root / 'isolated/raw')
            self.assertTrue(output.is_dir())
            self.assertEqual(sentinel.read_text(), 'original')

    def test_default_preserves_historical_location(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(raw_output_directory(directory), Path(directory))
