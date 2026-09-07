import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import requests
from scripts.single19_colab_oof_contents import fetch_small, validate_csv_header, verifier_python


class ContentsOOFTests(unittest.TestCase):
    def test_verifier_preserves_virtualenv_symlink_entrypoint(self):
        from pathlib import Path
        self.assertEqual(verifier_python(), str(Path.cwd() / '.venv/bin/python'))

    def session(self):
        return SimpleNamespace(url='https://example.invalid', token='synthetic-secret')

    def test_decodes_csv_base64_without_kernel_calls(self):
        columns = ['abstract', 'artifacts', 'intersection', 'lowpoly', 'noisy', 'open', 'partial', 'scale', 'set', 'simple', 'quality']
        csv = ('item_id,' + ','.join('p_OUTPUT:' + c for c in columns) + '\na,' + ','.join(['0.5'] * 11) + '\n').encode()
        body = json.dumps({'type': 'file', 'format': 'base64', 'content': base64.b64encode(csv).decode()}).encode()
        response = SimpleNamespace(status_code=200, iter_content=lambda chunk_size: [body], close=Mock())
        http = SimpleNamespace(get=Mock(return_value=response))
        result = fetch_small(http, self.session(), '/content/single19_aug/result/oof_image_fold_0.csv')
        self.assertEqual(result['bytes'], csv)
        validate_csv_header(result['bytes'])
        self.assertEqual(http.get.call_args.kwargs['timeout'], (5, 12))
        response.close.assert_called_once()

    def test_connection_error_never_echoes_secret(self):
        http = SimpleNamespace(get=Mock(side_effect=requests.ConnectionError('secret URL synthetic-secret')))
        result = fetch_small(http, self.session(), '/x')
        self.assertEqual(result, {'ok': False, 'error': 'transport_connection_error'})
        self.assertNotIn('synthetic-secret', str(result))

    def test_404_is_pending_not_vm_termination(self):
        response = SimpleNamespace(status_code=404, close=Mock())
        result = fetch_small(SimpleNamespace(get=Mock(return_value=response)), self.session(), '/x')
        self.assertEqual(result['error'], 'not_yet_present')

    def test_malformed_csv_columns_rejected(self):
        with self.assertRaises(ValueError):
            validate_csv_header(b'wrong,columns\n1,2\n')
