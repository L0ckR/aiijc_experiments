import json,tempfile,unittest
from pathlib import Path
import numpy as np
from src.single19_openshape_cache import build_cache,verify_cache,digest,content_key
from src.single19_openshape_gate import sample_item
class PointCacheTests(unittest.TestCase):
 def test_content_address_rows_equivalence_tamper_and_no_overwrite(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]]);f=np.array([[0,1,2],[0,2,3],[0,1,3]])
   ids=['a','b'];paths={}
   for item in ids:paths[item]=root/(item+'.npz');np.savez(paths[item],vertices=v,faces=f)
   hashes={i:digest(paths[i]) for i in ids};out,r=build_cache(root/'cache',ids,paths,hashes,'sampler',64)
   array,_=verify_cache(out,ids,hashes,'sampler',64)
   for i,item in enumerate(ids):np.testing.assert_array_equal(array[i],sample_item(v,f,item,64))
   with self.assertRaises(FileExistsError):build_cache(root/'cache',ids,paths,hashes,'sampler',64)
   del array;p=out/'points.npy';p.chmod(0o644)
   with p.open('r+b') as file:file.seek(-4,2);file.write(b'xxxx')
   with self.assertRaises(ValueError):verify_cache(out,ids,hashes,'sampler',64)
 def test_content_key_covers_order_source_input(self):
  a=content_key(['a','b'],{'a':'x','b':'y'},'s')[0]
  self.assertNotEqual(a,content_key(['b','a'],{'a':'x','b':'y'},'s')[0]);self.assertNotEqual(a,content_key(['a','b'],{'a':'x','b':'y'},'other')[0])
 def test_deadline_has_no_complete_marker(self):
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'x.npz';np.savez(p,vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
   with self.assertRaises(TimeoutError):build_cache(Path(temp)/'cache',['x'],{'x':p},{'x':digest(p)},'s',deadline=-1)
   self.assertFalse(list(Path(temp).rglob('complete.json')))

 def test_cached_dataset_preserves_requested_row_order_and_seed(self):
  from scripts.single19_openshape_compact import Points
  from src.single19_openshape_gate import item_seed
  points=np.arange(3*6*16,dtype=np.float32).reshape(3,6,16)
  dataset=Points(['c','a'],np.zeros((2,6),np.float32),np.zeros((2,11),np.float32),points,[2,0])
  for row,index,item in [(0,2,'c'),(1,0,'a')]:
   x,g,y,seed=dataset[row];np.testing.assert_array_equal(x.numpy(),points[index]);self.assertEqual(seed,item_seed(item))
   x[0,0]=-1;self.assertNotEqual(points[index,0,0],-1)
 def test_missing_complete_is_not_usable(self):
  with tempfile.TemporaryDirectory() as temp:
   with self.assertRaises(FileNotFoundError):verify_cache(temp,['a'],{'a':'x'},'s')
