"""Read-only fresh-proxy GET /api/kernels; no execute, connections or state writes."""
import datetime,json,logging
from pathlib import Path
import requests
from single19_colab_fresh_proxy import resolve_fresh_proxy,FreshProxyError
logging.disable(logging.CRITICAL)
r={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'session':'single19-ui','method':'GET /api/kernels only; no execution/state write'}
try:
 proxy,info=resolve_fresh_proxy('single19-ui');r['proxy_diagnostics']=info
 with requests.Session() as http:
  response=http.get(proxy.url.rstrip('/')+'/api/kernels',params={'authuser':'0','colab-runtime-proxy-token':proxy.token},timeout=(5,15),allow_redirects=False)
  r['http_status']=response.status_code
  if response.status_code==200:
   data=response.json()
   if not isinstance(data,list):r['error']='unexpected_response_type'
   else:
    r['kernel_count']=len(data)
    r['kernels']=[{key:k.get(key) for key in ('name','execution_state','connections','last_activity')} for k in data if isinstance(k,dict)]
except FreshProxyError as e:r['error']=str(e)
except Exception as e:r['error_class']=type(e).__name__
Path('reports/single19_colab_ui_kernel_state.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)
