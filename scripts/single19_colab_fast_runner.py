"""Fast isolated bootstrap: actual gradients before all PNGs, no Drive/FUSE."""
import concurrent.futures as cf
import json,os,subprocess,sys,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.single19_colab_fast_core import BACKBONE,REVISION,URL,digest,verify_bundle,select_subset,claim

def fetch(root,entry):
    dest=root/'images'/(entry['id']+'.png')
    if dest.exists() and digest(dest)==entry['sha256']:return
    for attempt in range(5):
        try:
            start=entry['offset'];end=start+entry['size']-1
            request=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=60) as response:
                if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('Exact byte range required')
                data=response.read(entry['size']+1)
            import hashlib
            if len(data)!=entry['size'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('PNG hash mismatch')
            temp=dest.with_suffix('.part');temp.write_bytes(data);temp.replace(dest);return
        except Exception:
            if attempt==4:raise
            time.sleep(min(2**attempt,8))

def main():
    root=Path.cwd()
    # Claim before starting any subprocess or download; a second dispatcher fails.
    with claim(root) as handle:handle.write(str(os.getpid()))
    def status(stage,**kw):
        record={'stage':stage,'time':time.time(),**kw};(root/'job_status.json').write_text(json.dumps(record));print(json.dumps(record),flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    def run(cmd):subprocess.run(cmd,check=True,env=env)
    pool=None
    try:
        verify_bundle(root);ids,entries=select_subset(root)
        (root/'early_subset.json').write_text(json.dumps({'ids':ids,'excluded_fold':0,'purpose':'gradient preflight, not benchmark','weight_revision':REVISION}))
        (root/'images').mkdir(exist_ok=True)
        target=root/'data/AIC_data/train'
        if target.exists() or target.is_symlink():raise FileExistsError('Fresh image link required')
        target.symlink_to(root/'images',target_is_directory=True)
        pool=cf.ThreadPoolExecutor(max_workers=16)
        # Submit two priority rows first; all remaining downloads overlap installs/HF/smoke.
        ordered=sorted(entries,key=lambda e:e['id'] not in ids)
        futures={e['id']:pool.submit(fetch,root,e) for e in ordered}
        def progress():
            n=0
            for future in cf.as_completed(futures.values()):
                future.result();n+=1
                if n%100==0:print('PNG',n,len(entries),flush=True)
        import threading
        monitor=threading.Thread(target=progress,daemon=True);monitor.start()
        status('installing_with_png_downloads',png_workers=16,early_rows=2)
        run([sys.executable,'-m','pip','install','timm==1.0.29','pandas','scipy','scikit-learn','iterative-stratification','requests','tqdm'])
        status('fetching_exact_weights',revision=REVISION)
        run([sys.executable,'-c',f"from huggingface_hub import snapshot_download; snapshot_download('timm/{BACKBONE}',revision='{REVISION}',allow_patterns=['config.json','model.safetensors'])"])
        for i in ids:futures[i].result()
        env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
        status('early_gradient_preflight',rows=2,benchmark=False)
        run([sys.executable,'-u','scripts/single19_colab_fast_train.py','early'])
        status('gradient_preflight_passed_waiting_pngs')
        for future in futures.values():future.result()
        pool.shutdown();pool=None;monitor.join()
        # Strong final barrier before full training: re-hash every organizer PNG.
        for e in entries:
            if digest(root/'images'/(e['id']+'.png'))!=e['sha256']:raise ValueError('Final PNG verification failed')
        (root/'images_complete.json').write_text(json.dumps({'rows':len(entries),'all_sha256_verified':True}))
        status('training_fold0',training_rows=5961,validation_rows=3003)
        run([sys.executable,'-u','scripts/single19_colab_fast_train.py','full'])
        for name in ['fold_0.pt','oof_image_fold_0.csv','history.json']:
            if not (root/'result'/name).is_file():raise FileNotFoundError(name)
        (root/'complete.json').write_text(json.dumps({'stage':'complete','exitcode':0,'full_refit':False,'revision':REVISION}))
        status('complete',exitcode=0)
    except Exception as error:
        status('failed',error=str(error),exitcode=getattr(error,'returncode',1));raise
    finally:
        if pool is not None:pool.shutdown(wait=False,cancel_futures=True)

if __name__=='__main__':main()
