"""Download only organizer PNG byte ranges, verifying every file against local TAR."""
import argparse,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

URL='https://rndml-team-xr.obs.ru-moscow-1.hc.sbercloud.ru/mazurov/AIC_data.tar'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.')
    args=ap.parse_args();root=Path(args.root);out=root/'images';out.mkdir(exist_ok=True)
    entries=json.loads((root/'png_ranges.json').read_text())
    def fetch(entry):
        dest=out/(entry['id']+'.png')
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==entry['sha256']:return
        for attempt in range(5):
            try:
                start=entry['offset'];end=start+entry['size']-1
                with requests.get(URL,headers={'Range':f'bytes={start}-{end}'},timeout=(15,60),stream=True) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                        raise ValueError('Server did not honor exact byte range')
                    data=response.raw.read(entry['size']+1)
                if len(data)!=entry['size'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('PNG checksum mismatch')
                temp=dest.with_suffix('.part');temp.write_bytes(data);temp.replace(dest);return
            except Exception:
                if attempt==4:raise
                time.sleep(min(2**attempt,8))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for number,_ in enumerate(pool.map(fetch,entries),1):
            if number%100==0:print('PNG',number,len(entries),flush=True)
    (root/'images_complete.json').write_text(json.dumps({'rows':len(entries),'all_sha256_verified':True}))
    print('IMAGES_COMPLETE',len(entries),flush=True)


if __name__=='__main__':main()
