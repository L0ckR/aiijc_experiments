"""Bounded read-only Contents API snapshots without executing kernel cells."""
import argparse
import base64
import datetime
import json
import re
from pathlib import Path
from urllib.parse import quote


def redact(value, token=''):
    value = str(value)
    if token:
        value = value.replace(token, 'REDACTED')
    value = re.sub(r'(colab-runtime-proxy-token=)[^ &\s]+', r'\1REDACTED', value)
    value = re.sub(r'("(?:access_token|refresh_token)"\s*:\s*")[^"]*', r'\1REDACTED', value)
    return value


def fetch_file(http, session, remote_path):
    import requests
    try:
        response = http.get(session.url.rstrip('/') + '/api/contents/' + quote(remote_path.strip('/'), safe='/'),
                            params={'authuser': '0', 'colab-runtime-proxy-token': session.token, 'content': '1'},
                            timeout=(5, 15))
        if response.status_code != 200:
            return {'ok': False, 'error': 'http_status', 'status_code': response.status_code}
        data = response.json()
        if data.get('type') != 'file':
            return {'ok': False, 'error': 'unexpected_contents_type'}
        content = data.get('content', '')
        if data.get('format') == 'base64':
            content = base64.b64decode(content, validate=True).decode(errors='replace')
        if not isinstance(content, str):
            return {'ok': False, 'error': 'unexpected_contents_format'}
        return {'ok': True, 'last_modified': data.get('last_modified'), 'text': redact(content, session.token)}
    except requests.Timeout:
        return {'ok': False, 'error': 'transport_timeout'}
    except requests.ConnectionError:
        return {'ok': False, 'error': 'transport_connection_error'}
    except requests.RequestException:
        return {'ok': False, 'error': 'transport_request_error'}
    except Exception:
        # Never stringify exceptions: requests embeds the secret query URL.
        return {'ok': False, 'error': 'response_decode_error'}


def main():
    import requests
    from colab_cli.common import state
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', required=True)
    parser.add_argument('--root', default='/content/single19_aug')
    parser.add_argument('--output', required=True)
    parser.add_argument('--fresh-proxy',action='store_true',help='Resolve existing assignment proxy in memory; no local state writes')
    args = parser.parse_args()
    if Path(args.root).parent != Path('/content') or not Path(args.root).name.startswith('single19_'):
        raise ValueError('Only the dedicated project directory is supported')
    proxy_diagnostics=None
    if args.fresh_proxy:
        from single19_colab_fresh_proxy import resolve_fresh_proxy,FreshProxyError
        try:session,proxy_diagnostics=resolve_fresh_proxy(args.session)
        except FreshProxyError as error:
            result={'session':args.session,'error':str(error),'method':'bounded fresh assignments GET, no kernel/state writes'}
            Path(args.output).write_text(json.dumps(result,indent=2));print(json.dumps(result));return
    else:
        session = state.store.get(args.session)
        if session is None:
            raise ValueError('Named session is absent from local CLI state')
    result = {'session': args.session, 'root': args.root,
              'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'method': 'read-only Contents API, no kernel execution', 'files': {},
              'note': 'Transport errors do not establish VM or worker termination; file PID is not liveness proof.'}
    if proxy_diagnostics is not None:result['proxy_diagnostics']=proxy_diagnostics
    with requests.Session() as http:
        for name in ('job_status.json', 'job.log', 'result/history.json', 'complete.json'):
            record = fetch_file(http, session, args.root + '/' + name)
            if record['ok']:
                text = record.pop('text')
                if name.endswith('.json'):
                    try:
                        record['data'] = json.loads(text)
                    except json.JSONDecodeError:
                        record['error'] = 'incomplete_json_during_write'
                else:
                    record['tail'] = text.splitlines()[-15:]
            result['files'][name] = record
            if record.get('error', '').startswith('transport_'):
                break
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    safe = json.dumps(result, indent=2)
    target.write_text(safe)
    print(safe, flush=True)


if __name__ == '__main__':
    main()
