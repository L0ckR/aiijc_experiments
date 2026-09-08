"""Bounded transfer through installed official Colab client, no secret logging."""
import argparse, json, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from colab_cli.common import state
from colab_cli.contents import ContentsClient

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--session',required=True);parser.add_argument('--bundle',required=True);parser.add_argument('--remote',required=True);args=parser.parse_args()
    logging.disable(logging.CRITICAL);session=state.store.get(args.session)
    if session is None:raise RuntimeError('Saved Colab session not found')
    original=requests.request
    def bounded(*a,**kw):kw.setdefault('timeout',(15,180));return original(*a,**kw)
    requests.request=bounded;folder=Path(args.bundle);manifest=json.loads((folder/'transfer_manifest.json').read_text());entries=[r['file'] for r in manifest['chunks']]+['transfer_manifest.json'];start=time.monotonic()
    def upload(name):
        for attempt in range(3):
            try:ContentsClient(session).upload(str(folder/name),args.remote+'/'+name);return name
            except Exception as error:
                status=getattr(getattr(error,'response',None),'status_code',None)
                if attempt==2:raise RuntimeError('Transfer failed: '+name+' HTTP '+str(status)) from None
    with ThreadPoolExecutor(4) as pool:
        for n,name in enumerate(pool.map(upload,entries),1):
            result={'uploaded':n,'total':len(entries),'last_file':name,'seconds':time.monotonic()-start};(folder/'transfer_status.json').write_text(json.dumps(result))
            if n%10==0 or n==len(entries):print(json.dumps(result),flush=True)

if __name__=='__main__':main()
