"""One assignments GET + read-only Contents using fresh in-memory proxy only."""
import datetime,json,logging,sys
from pathlib import Path
from types import SimpleNamespace
import requests
logging.disable(logging.CRITICAL)
from colab_cli.common import state
from single19_colab_contents_monitor import fetch_file

def main():
    saved=state.store.get('single19-ui')
    result={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'session':'single19-ui','method':'one assignments GET; Contents GET only; no state writes'}
    if saved is None:
        result['error']='local_handle_absent';return result
    client=state.client
    original=client.session.request
    def bounded(method,url,**kwargs):
        kwargs.setdefault('timeout',(5,15));return original(method,url,**kwargs)
    client.session.request=bounded
    assignments=client.list_assignments()
    matches=[a for a in assignments if a.endpoint==saved.endpoint]
    result.update(server_assignments=len(assignments),same_endpoint_count=len(matches),local_running_flag=bool(saved.running),local_last_execution=saved.last_execution,creation_metadata_available=False)
    if not matches:
        result['verdict']='original_endpoint_absent_from_successful_server_listing';return result
    if len(matches)!=1:
        result['error']='ambiguous_endpoint';return result
    a=matches[0];proxy=a.runtime_proxy_info
    result.update(server_accelerator=a.accelerator.value,server_variant=a.variant.name,proxy_url_matches_saved=proxy.url==saved.url,proxy_token_matches_saved=proxy.token==saved.token,proxy_expires_in_seconds=proxy.token_expires_in_seconds)
    fresh=SimpleNamespace(url=proxy.url,token=proxy.token)
    result['files']={}
    with requests.Session() as http:
        for name in ('job_status.json','job.log','result/history.json','complete.json'):
            record=fetch_file(http,fresh,'/content/single19_aug/'+name)
            if record['ok']:
                text=record.pop('text')
                if name.endswith('.json'):
                    try:record['data']=json.loads(text)
                    except json.JSONDecodeError:record['error']='incomplete_json'
                else:record['tail']=text.splitlines()[-12:]
            result['files'][name]=record
            if record.get('error','').startswith('transport_'):break
    return result

if __name__=='__main__':
    try:r=main()
    except BaseException as e:r={'session':'single19-ui','error_class':type(e).__name__,'detail':'exception text suppressed to avoid secrets'}
    output=json.dumps(r,indent=2)
    Path('reports/single19_colab_fresh_assignment_probe.json').write_text(output)
    print(output,flush=True)
