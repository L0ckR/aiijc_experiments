"""Wait for owned component GPU completion, then fixed resource and full stages."""
import argparse,json,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_component_context_pipeline import process_ended,sha,write

def main(c):
    out=Path(c['output']);assert not out.exists();out.mkdir(parents=True)
    for p,h in c['input_sha256'].items():assert sha(p)==h,p
    root=Path(c['component_output'])
    while True:
        if (root/'failure.json').exists():raise RuntimeError('Component encoder failed')
        if (root/'complete.json').exists() and process_ended(c['component_pid'],c['component_start_ticks']):break
        write(out/'progress.json',{'status':'waiting_component_gpu'})
        time.sleep(30)
    assert json.loads((root/'complete.json').read_text())['status']=='completed'
    for stage in c['stages']:
        for p,h in c['input_sha256'].items():assert sha(p)==h,p
        with (out/(stage['name']+'.log')).open('x') as log:
            p=subprocess.Popen(stage['command'],stdout=log,stderr=subprocess.STDOUT)
            write(out/'progress.json',{'status':'running','stage':stage['name'],'pid':p.pid});assert p.wait()==0,stage['name']
        assert json.loads(Path(stage['result']).read_text())['status']==stage['expected_status']
    write(out/'complete.json',{'status':'completed'})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.loads(Path(a.config).read_text())
    if Path(c['output']).exists():raise RuntimeError('Fresh output required')
    try:main(c)
    except BaseException as e:
        Path(c['output']).mkdir(parents=True,exist_ok=True);write(Path(c['output'])/'failure.json',{'error':repr(e)});raise
