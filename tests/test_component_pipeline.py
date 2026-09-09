import os
from pathlib import Path
import tempfile
import unittest

from scripts.run_component_context_pipeline import pins, process_ended, sha


class PipelineContract(unittest.TestCase):
    def test_live_process_is_not_done_but_reused_pid_does_not_block(self):
        pid = os.getpid()
        start = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]
        self.assertFalse(process_ended(pid, start))
        self.assertTrue(process_ended(pid, str(int(start) - 1)))

    def test_changed_command_config_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json'
            config.write_text('{}')
            expected = {'input_sha256': {str(config): sha(config)}}
            pins(expected)
            config.write_text('{"changed":true}')
            with self.assertRaises(ValueError):
                pins(expected)


if __name__ == '__main__':
    unittest.main()
