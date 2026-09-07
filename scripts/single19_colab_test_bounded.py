"""Offline deadline checks; no authentication, endpoint, or VM is contacted."""
import threading
import time
import unittest
from types import SimpleNamespace
from single19_colab_bounded import DeadlineEvent


class DeadlineTests(unittest.TestCase):
    def test_missing_message_raises_at_deadline(self):
        event = DeadlineEvent(threading.Event())
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            event.wait(.02)
        self.assertLess(time.monotonic() - started, .2)

    def test_expired_deadline_with_stale_event_also_raises(self):
        event = DeadlineEvent(threading.Event())
        event.set()
        with self.assertRaises(TimeoutError):
            event.wait(0)

    def test_message_delivery_and_event_operations_preserved(self):
        event = DeadlineEvent(threading.Event())
        self.assertFalse(event.is_set())
        event.set()
        self.assertTrue(event.wait(.1))
        self.assertTrue(event.wait(None))
        event.clear()
        self.assertFalse(event.is_set())

    def test_installed_sdk_loop_exits_without_iopub_messages(self):
        try:
            from jupyter_kernel_client.wsclient import KernelWebSocketClient
        except ImportError:
            self.skipTest('Run with Colab CLI interpreter for SDK integration test')
        ready = threading.Event()
        ready.set()
        fake = SimpleNamespace(
            iopub_channel=SimpleNamespace(is_alive=lambda: True, msg_ready=lambda: False),
            connection_ready=ready, _interactive_lock=threading.Lock(),
            _message_received=DeadlineEvent(threading.Event()),
            execute=lambda *a, **kw: 'offline-test-message-id',
        )
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            KernelWebSocketClient.execute_interactive(
                fake, 'no remote execution', allow_stdin=False, timeout=.02,
                stdin_hook=lambda _: None, output_hook=lambda _: None)
        self.assertLess(time.monotonic() - started, .2)


if __name__ == '__main__':
    unittest.main()
