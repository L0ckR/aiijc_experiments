"""Offline monitor checks: no remote endpoint or credentials are accessed."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import requests
from single19_colab_contents_monitor import fetch_file, redact


class MonitorTests(unittest.TestCase):
    def test_http_get_only_with_finite_timeouts(self):
        response = SimpleNamespace(status_code=200, json=lambda: {'type': 'file', 'format': 'text', 'content': 'hello'})
        http = SimpleNamespace(get=Mock(return_value=response))
        result = fetch_file(http, SimpleNamespace(url='https://example.invalid', token='fictional-test-token'), '/content/single19_aug/job.log')
        self.assertTrue(result['ok'])
        self.assertEqual(http.get.call_args.kwargs['timeout'], (5, 15))

    def test_exception_cannot_echo_credentials(self):
        http = SimpleNamespace(get=Mock(side_effect=requests.ConnectionError('url?token=fictional-test-secret')))
        result = fetch_file(http, SimpleNamespace(url='https://example.invalid', token='fictional-test-secret'), '/x')
        self.assertEqual(result, {'ok': False, 'error': 'transport_connection_error'})

    def test_known_and_json_tokens_redacted(self):
        text = 'known-token {"access_token": "fictional-secret", "refresh_token":"fictional-refresh"}'
        result = redact(text, 'known-token')
        for secret in ('known-token', 'fictional-secret', 'fictional-refresh'):
            self.assertNotIn(secret, result)


if __name__ == '__main__':
    unittest.main()
