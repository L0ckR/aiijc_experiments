import contextlib,io,json,logging,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from single19_colab_fresh_proxy import resolve_fresh_proxy,FreshProxyError

SECRET='fictional-proxy-token-never-serialize'
class FakeClient:
    colab_domain='https://example.invalid'
    def __init__(self,assignments,error=None):self.assignments=assignments;self.error=error;self.calls=[]
    def _issue_request(self,url,**kwargs):
        self.calls.append((url,kwargs))
        logging.critical(SECRET)
        if self.error:raise self.error
        return NS(assignments=self.assignments)

def setup_case(error=None,empty=False):
    saved=NS(endpoint='existing-endpoint',url='https://example.invalid/old',token='old-fake-token')
    assignment=NS(endpoint='existing-endpoint',accelerator=NS(value='T4'),variant=NS(name='GPU'),runtime_proxy_info=NS(url='https://example.invalid/fresh',token=SECRET,token_expires_in_seconds=3600))
    client=FakeClient([] if empty else [assignment],error)
    return NS(store=NS(get=lambda name:saved),client=client)

class FreshProxyTests(unittest.TestCase):
    def test_fresh_read_only_request_and_safe_diagnostics(self):
        state=setup_case();stream=io.StringIO()
        with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            proxy,info=resolve_fresh_proxy('single19-ui',state)
        self.assertEqual(proxy.token,SECRET);self.assertFalse(info['proxy_token_matches_saved'])
        self.assertEqual(len(state.client.calls),1);self.assertTrue(state.client.calls[0][0].endswith('/assignments'))
        self.assertEqual(state.client.calls[0][1]['timeout'],(5,15))
        self.assertNotIn(SECRET,stream.getvalue()+json.dumps(info)+repr(proxy))
        self.assertFalse(hasattr(proxy,'__dict__'))
        with self.assertRaises(TypeError):json.dumps(proxy)
    def test_sdk_secret_debug_logging_suppressed_and_restored(self):
        stream=io.StringIO();handler=logging.StreamHandler(stream);logging.getLogger().addHandler(handler)
        before=logging.root.manager.disable
        try:resolve_fresh_proxy('single19-ui',setup_case())
        finally:logging.getLogger().removeHandler(handler)
        self.assertNotIn(SECRET,stream.getvalue());self.assertEqual(logging.root.manager.disable,before)
    def test_cli_client_getter_never_used_for_fresh_initialization(self):
        fake=setup_case()
        class NeverAuthFlow:
            _client=None
            store=fake.store
            @property
            def client(self):raise AssertionError('Unsafe CLI auth getter')
        with patch('single19_colab_fresh_proxy._read_only_client',return_value=fake.client):
            proxy,_=resolve_fresh_proxy('single19-ui',NeverAuthFlow())
        self.assertEqual(proxy.token,SECRET)
    def test_raw_exception_not_exposed(self):
        with self.assertRaises(FreshProxyError) as caught:resolve_fresh_proxy('single19-ui',setup_case(error=RuntimeError(SECRET)))
        self.assertEqual(str(caught.exception),'assignments_request_failed');self.assertTrue(caught.exception.__suppress_context__)
    def test_absent_endpoint_distinct_from_request_failure(self):
        with self.assertRaisesRegex(FreshProxyError,'endpoint_absent_from_successful_listing'):resolve_fresh_proxy('single19-ui',setup_case(empty=True))

if __name__=='__main__':unittest.main()
