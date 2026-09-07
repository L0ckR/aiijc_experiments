"""Read-only compact cache acceptance: exact IDs, recorded hashes, source headers."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='2'
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.single19_topology_extract_compact import validate_parts
from scripts.single19_topology_gate import validate_cache
from src.paths import build_file_index,resolve_split_dir

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    cache=Path('data/single19_topology_compact')
    ap=argparse.ArgumentParser();ap.add_argument('--wait-pid',type=int);ap.add_argument('--wait-seconds',type=int,default=1200);args=ap.parse_args()
    if args.wait_pid:
        def identity():
            try:return Path(f'/proc/{args.wait_pid}/stat').read_text().rsplit(')',1)[1].split()[19]
            except FileNotFoundError:return None
        original=identity();deadline=time.monotonic()+args.wait_seconds
        while not (cache/'complete.json').exists():
            if (cache/'resume_failed.json').exists():raise RuntimeError('Extraction failed; no automatic restart')
            if original is None or identity()!=original:raise RuntimeError('Extraction exited without complete cache')
            if time.monotonic()>=deadline:raise TimeoutError('Cache audit dependency deadline exceeded')
            time.sleep(30)
    if not (cache/'complete.json').exists():
        print(json.dumps({'status':'pending','reason':'complete.json absent'}));return 2
    complete_sha=sha(cache/'complete.json')
    original_ids=validate_parts()
    manifest=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text())
    parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']]
    meta,ids,indices,arrays=validate_cache(cache,parts)
    assert ids==original_ids
    assert sha(cache/'ids.json')==meta['ids_sha256']
    assert sha(meta['manifest'])==meta['manifest_sha256']
    for key in arrays:assert sha(cache/(key+'.npy'))==meta['array_sha256'][key],key
    index=build_file_index(resolve_split_dir(Path('data/AIC_data'),'train'),'.npz')
    checked=0
    for i,item in enumerate(ids):
        record=json.loads((Path('reports/single19_topology_compact')/(item+'.json')).read_text())
        assert record['item_id']==item and record['ok'] is True
        for key,array in arrays.items():
            assert hashlib.sha256(array[i].tobytes()).hexdigest()==record['array_sha256'][key],(item,key)
        assert item in index
        # Headers alone validate the real source's face/vertex extents; no extraction.
        with zipfile.ZipFile(index[item]) as archive:
            for name in ('faces','vertices'):
                with archive.open(name+'.npy') as stream:
                    version=np.lib.format.read_magic(stream)
                    reader={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}[version]
                    shape,_,_=reader(stream)
                    assert shape==(record[name],3),(item,name)
        mask=arrays['mask'][i];faceids=arrays['face_ids'][i]
        assert np.all(faceids[mask]<record['faces'])
        assert np.array_equal(mask,np.arange(mask.shape[1])[None,:]<mask.sum(1)[:,None])
        for patch,valid in zip(faceids,mask):assert len(np.unique(patch[valid]))==valid.sum()
        checked+=1
    equivalence=json.loads(Path('reports/single19_topology_csr_retry/results.json').read_text())
    report={'status':'pass','rows':checked,'parts':[len(i) for i in indices],'exact_previous_manifest_ids':True,'all_array_file_and_worker_row_hashes_match':True,'all_source_npz_headers_match_worker_extents':True,'face_indices_in_range_unique_with_contiguous_mask':True,'real_full_array_reference_comparisons':equivalence['reference_real_equivalence_examples'],'limitation':'Hashes establish completed cache versus producer records, not an independent re-extraction of every mesh. Only the three existing real reference comparisons establish reference/CSR equivalence directly; synthetic pathological tests complement them.'}
    Path('reports/single19_topology_cache_independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    assert sha(cache/'complete.json')==complete_sha,'Completion record changed during audit'
    marker={'status':'pass','cache_complete_sha256':complete_sha,'rows':checked,'audit':'reports/single19_topology_cache_independent_audit.json'}
    target=Path('reports/single19_topology_gate_review.json');temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(marker,indent=2)+'\n');temporary.replace(target)
    print(json.dumps(report,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
