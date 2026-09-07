import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from single19_giant_colab_watch import WaitingReads,FreshProxyError

class WaitingReadTests(unittest.TestCase):
 def test_transient_recovery_never_claims_completion(self):
  now=[0];reads=WaitingReads(180,lambda:now[0]);attempts=[0]
  def assignment():
   attempts[0]+=1
   if attempts[0]==1:raise FreshProxyError('assignments_connection_error')
   return object()
  r=reads.read(assignment,lambda _: {'ok':False,'error':'transport_timeout'});self.assertFalse(r['ok']);self.assertTrue(r['waiting_retry']);self.assertEqual(reads.delay,30)
  now[0]+=30;r=reads.read(assignment,lambda _: {'ok':False,'error':'transport_timeout'});self.assertFalse(r['ok']);self.assertEqual(reads.delay,60)
  now[0]+=60;r=reads.read(assignment,lambda _: {'ok':True,'text':'{"stage":"complete","exitcode":0}'});self.assertTrue(r['ok']);self.assertEqual(reads.delay,30);self.assertEqual(reads.failures,0)
 def test_deadline_bounds_repeated_transient_reads(self):
  now=[0];reads=WaitingReads(60,lambda:now[0]);calls=[0]
  def assignment():calls[0]+=1;raise FreshProxyError('assignments_timeout')
  for t in [0,30]:now[0]=t;self.assertFalse(reads.read(assignment,lambda _:None)['ok'])
  now[0]=60
  with self.assertRaises(TimeoutError):reads.read(assignment,lambda _:None)
  self.assertEqual(calls[0],2)
 def test_authoritative_missing_assignment_is_fatal(self):
  reads=WaitingReads(100,lambda:0)
  def assignment():raise FreshProxyError('endpoint_absent_from_successful_listing')
  with self.assertRaises(FreshProxyError):reads.read(assignment,lambda _:None)
 def test_missing_complete_is_normal_wait_not_success(self):
  reads=WaitingReads(100,lambda:0);r=reads.read(lambda:object(),lambda _: {'ok':False,'error':'http_status','status_code':404})
  self.assertFalse(r['ok']);self.assertNotIn('waiting_retry',r)
