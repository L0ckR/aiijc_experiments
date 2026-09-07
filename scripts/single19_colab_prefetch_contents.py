"""Contents-only bounded prefetch snapshot; no kernel commands."""
import datetime
import json
from pathlib import Path
import requests
from colab_cli.common import state
from single19_colab_contents_monitor import fetch_file

session = state.store.get('single19-alt')
result = {'session': 'single19-alt', 'time': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'method': 'Contents API only', 'files': {}}
if session is None:
    result['error'] = 'session_not_in_local_state'
else:
    with requests.Session() as http:
        for name in ('prefetch_complete.json', 'prefetch_failed.json', 'prefetch.log'):
            record = fetch_file(http, session, '/content/single19_tools/' + name)
            if record['ok']:
                text = record.pop('text')
                if name.endswith('.json'):
                    try: record['data'] = json.loads(text)
                    except json.JSONDecodeError: record['error'] = 'incomplete_json'
                else: record['tail'] = text.splitlines()[-20:]
            result['files'][name] = record
            if record.get('error', '').startswith('transport_'): break
out = json.dumps(result, indent=2)
Path('reports/single19_colab_alt_prefetch_contents.json').write_text(out)
print(out, flush=True)
