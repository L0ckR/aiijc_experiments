import tempfile
from pathlib import Path
from unittest.mock import patch
from scripts.run_component_context_streaming_pipeline_r01 import dependency_ready

def test_start_without_render_complete():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'results.json').write_text('{}')
        with patch('scripts.run_component_context_streaming_pipeline_r01.process_ended',return_value=True):
            assert dependency_ready(p,123,'1')

def test_require_gpu_terminal_and_result():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        with patch('scripts.run_component_context_streaming_pipeline_r01.process_ended',return_value=True):
            assert not dependency_ready(p,123,'1')
        (p/'results.json').write_text('{}')
        with patch('scripts.run_component_context_streaming_pipeline_r01.process_ended',return_value=False):
            assert not dependency_ready(p,123,'1')
