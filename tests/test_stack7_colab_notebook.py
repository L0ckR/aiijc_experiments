"""Packaging contracts; these checks do not claim a full Colab training run."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.build_stack7_colab_notebook import ROOT, PATCH_FILES, PATH_GUARD


class StandaloneNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads((ROOT/'notebooks/stack7_lb1459367_colab.ipynb').read_text())
        cls.bundle_path = ROOT/'notebooks/stack7_lb1459367_source.zip'

    def test_all_code_cells_compile_and_ids_unique(self):
        ids = []
        for i, cell in enumerate(self.notebook['cells']):
            ids.append(cell['id'])
            if cell['cell_type'] == 'code':
                compile(cell['source'], f'notebook_cell_{i}', 'exec')
                self.assertEqual(cell['outputs'], [])
        self.assertEqual(len(ids), len(set(ids)))

    def test_embedded_bootstrap_works_without_repository_or_network(self):
        cell = next(c['source'] for c in self.notebook['cells'] if 'PAYLOAD_B64 =' in c['source'])
        with tempfile.TemporaryDirectory() as directory:
            scope = {'SOURCE': Path(directory), 'hashlib': hashlib, 'json': json}
            exec(compile(cell, 'embedded_bootstrap', 'exec'), scope)
            self.assertEqual(base64.b64decode(scope['PAYLOAD_B64']), self.bundle_path.read_bytes())
            self.assertTrue((Path(directory)/'scripts/colab_stack7_pipeline.py').is_file())
            # Existing locally modified code must not be silently overwritten on resume.
            (Path(directory)/'src/config.py').write_text('# changed\n')
            with self.assertRaisesRegex(RuntimeError, 'изменён файл'):
                exec(compile(cell, 'embedded_bootstrap', 'exec'), scope)

    def test_only_path_guards_change_in_historical_model_sources(self):
        with zipfile.ZipFile(self.bundle_path) as archive:
            manifest = json.loads(archive.read('BUNDLE_MANIFEST.json'))
            changed = set()
            for name, entry in manifest['sources'].items():
                original = (ROOT/name).read_bytes()
                self.assertEqual(hashlib.sha256(original).hexdigest(), entry['repository_sha256'])
                bundled = archive.read(name)
                if bundled != original:
                    changed.add(name)
                    self.assertIn(name, PATCH_FILES)
                    expected = original.decode().replace(PATH_GUARD,
                        '    # Portable bundle: configured model-root containment is enforced above.\n')
                    self.assertEqual(bundled.decode(), expected)
            self.assertEqual(changed, PATCH_FILES)

    def test_no_trained_artifacts_and_exact_seven_sources(self):
        banned = {'.npy', '.npz', '.pt', '.pth', '.cbm', '.joblib', '.pkl', '.safetensors'}
        with zipfile.ZipFile(self.bundle_path) as archive:
            self.assertFalse([n for n in archive.namelist() if Path(n).suffix in banned])
            manifest = json.loads(archive.read('assets/stack7/manifest.json'))
            self.assertEqual(len(manifest['sources']), 7)
            self.assertEqual(set(manifest['sources']), set(manifest['full_jobs']))
            self.assertEqual(set(manifest['sources']), set(json.loads(
                archive.read('assets/stack7/full_common_config.json'))['sources']))
            for value in ('folds', 'test_ids', 'geometry87_schema', 'meta_config'):
                self.assertIn('assets/stack7/'+manifest[value], archive.namelist())


if __name__ == '__main__':
    unittest.main()
