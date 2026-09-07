import datetime
import unittest

from scripts.single19_drive_attach import access_only


class AccessOnlyTest(unittest.TestCase):
    def test_persistent_secrets_are_excluded(self):
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        token = {'access_token': 'synthetic-access', 'token_type': 'Bearer',
                 'expiry': '2026-01-01T01:00:00Z', 'refresh_token': 'synthetic-refresh',
                 'client_secret': 'synthetic-secret'}
        result = access_only(token, now)
        self.assertEqual(set(result), {'access_token', 'token_type', 'expiry'})
        self.assertEqual(token['refresh_token'], 'synthetic-refresh')

    def test_expired_or_nearly_expired_tokens_are_rejected(self):
        now = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        for expiry in ['2025-12-31T23:59:00Z', '2026-01-01T00:04:00Z', '2026-01-01T01:00:00']:
            with self.assertRaises(ValueError):
                access_only({'access_token': 'synthetic', 'expiry': expiry}, now)

class BoundedExecutionTest(unittest.TestCase):
    def test_only_kernel_execution_is_wrapped(self):
        from scripts.single19_drive_attach import execution_command
        command = ['colab', 'exec', '-s', 'test', '-f', 'prepare.py']
        wrapped = execution_command(command, True)
        self.assertTrue(wrapped[1].endswith('single19_colab_bounded.py'))
        self.assertEqual(wrapped[2:], command[1:])
        self.assertEqual(execution_command(command), command)
        upload = ['colab', 'upload', 'source', 'destination']
        self.assertEqual(execution_command(upload, True), upload)
