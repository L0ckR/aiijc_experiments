import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.audit_normal_structure_cache import completed_result, require_hash, validate_arrays, inspect_chunks


class NormalCacheAuditContract(unittest.TestCase):
    def test_missing_or_incomplete_result_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                completed_result(directory)
            path=Path(directory)/'results.json'
            path.write_text(json.dumps({'status':'running','rows':8964,'shape':[8964,66]}))
            with self.assertRaises(ValueError):
                completed_result(directory)
            self.assertFalse((Path(directory)/'independent_audit.json').exists())

    def test_schema_and_ids_exact(self):
        ids=np.array(['a','b']);names=np.array([f'n{i}' for i in range(66)]);x=np.zeros((2,66))
        validate_arrays(ids,x,names,ids,names)
        with self.assertRaises(ValueError):
            validate_arrays(ids,x,names[::-1],ids,names)
        with self.assertRaises(ValueError):
            validate_arrays(ids[::-1],x,names,ids,names)
        x[0,0]=np.nan
        with self.assertRaises(ValueError):
            validate_arrays(ids,x,names,ids,names)

    def test_wrong_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'file';path.write_bytes(b'content')
            with self.assertRaises(ValueError):
                require_hash(path,'0'*64)

    def test_chunk_value_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'chunk.npz';ids=np.array(['a']);names=np.array([f'n{i}' for i in range(66)])
            np.savez(path,index=np.array([0]),item_id=ids,features=np.zeros((1,66)),feature_names=names,image_sha256=np.array(['0'*64]))
            with self.assertRaisesRegex(ValueError,'Chunk values'):
                inspect_chunks([path],ids,names,Path(directory),np.ones((1,66)))


if __name__=='__main__':unittest.main()
