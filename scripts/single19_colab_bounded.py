"""Process-local workaround for an unbounded Jupyter IOPub timeout loop.

Invoke using the existing Colab CLI Python interpreter, followed by normal CLI
arguments. No installed packages are modified. A timeout closes the client
connection through normal CLI cleanup; it does not stop or restart the VM.
"""
import functools


class DeadlineEvent:
    """Turn an expired message wait into a real execution timeout."""
    def __init__(self, event):
        self.event = event

    def set(self):
        return self.event.set()

    def clear(self):
        return self.event.clear()

    def is_set(self):
        return self.event.is_set()

    def wait(self, timeout=None):
        if timeout is not None and timeout <= 0:
            raise TimeoutError('Colab execution deadline expired while waiting for IOPub idle')
        received = self.event.wait(timeout=timeout)
        if timeout is not None and not received:
            raise TimeoutError('Colab execution deadline expired while waiting for IOPub message')
        return received


def install_process_local_fix():
    from jupyter_kernel_client.wsclient import KernelWebSocketClient
    if getattr(KernelWebSocketClient, '_single19_deadline_fixed', False):
        return
    original = KernelWebSocketClient.__init__

    @functools.wraps(original)
    def bounded_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._message_received = DeadlineEvent(self._message_received)

    KernelWebSocketClient.__init__ = bounded_init
    KernelWebSocketClient._single19_deadline_fixed = True


def main():
    install_process_local_fix()
    from colab_cli.cli import app
    app()


if __name__ == '__main__':
    main()
