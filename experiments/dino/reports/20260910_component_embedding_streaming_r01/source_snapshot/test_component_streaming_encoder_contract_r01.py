import json
import tempfile
import threading
import unittest
from pathlib import Path
from scripts.extract_component_embeddings_streaming_r01 import UpstreamFailure, await_renderer_record, read_json_retry, same_renderer_record

class StreamingContractTest(unittest.TestCase):
    def test_partial_json_retries_to_readable_record(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'record.json'; path.write_text('{')
            # Bounded retry must fail safely rather than treating a partial write as a record.
            with self.assertRaises(TimeoutError): read_json_retry(path, 2, 0)
            path.write_text(json.dumps({'item_id':'x','failure':None}))
            self.assertEqual(read_json_retry(path, 1, 0)['item_id'],'x')
    def test_delayed_record_arrives_in_manifest_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'records').mkdir()
            target=root/'records'/'x.json'
            timer=threading.Timer(.01, lambda: target.write_text(json.dumps({'item_id':'x','failure':None})))
            timer.start()
            self.assertEqual(await_renderer_record(root,'x',20,.01)['item_id'],'x')
            timer.join()
    def test_terminal_record_nonartifact_mutation_is_rejected(self):
        seen={'item_id':'x','artifact_sha256':'a','mesh_sha256':'m','object_available':True,'failure':None}
        changed={**seen,'object_available':False}
        self.assertFalse(same_renderer_record(seen,changed))
        self.assertTrue(same_renderer_record(seen,dict(seen)))
    def test_upstream_failure_and_item_mismatch_abort(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); root.mkdir(exist_ok=True)
            (root/'failure.json').write_text('{}')
            with self.assertRaises(UpstreamFailure): await_renderer_record(root,'x',1,0)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'records').mkdir(); (root/'records'/'x.json').write_text(json.dumps({'item_id':'wrong','failure':None}))
            with self.assertRaises(UpstreamFailure): await_renderer_record(root,'x',1,0)

if __name__=='__main__': unittest.main()
