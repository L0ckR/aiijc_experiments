import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scripts.probe_component_transform_prefetch import batches, transform_batches, exact_compare
from scripts.finetune_dinov2_v2 import cache_transform


def fixture():
    rng=np.random.default_rng(42)
    d={'whole_gray':rng.integers(0,256,(6,19,19),dtype=np.uint8),
       'group_gray':rng.integers(0,256,(9,6,19,19),dtype=np.uint8),
       'group_mask':np.zeros((9,6,19,19),np.uint8)}
    d['group_mask'][0,2,1,1]=1
    d['group_mask'][3,:,1,1]=1
    d['group_mask'][8,[1,4],1,1]=1
    return d


def test_exact_batch_boundaries_and_empty_skipping():
    d=fixture();b=batches(d)
    assert [len(x) for x in b]==[6,1,6,2]
    assert np.array_equal(b[1][0,:,:,0],d['group_gray'][0,2])
    assert np.array_equal(b[3][:,:,:,0],d['group_gray'][8,[1,4]])


def test_threaded_transform_bitexact():
    torch.set_num_threads(2)
    tf=cache_transform(json.loads(Path('data/dinov2_b336/config.json').read_text()))
    d=fixture();plans,reference=transform_batches(d,tf)
    with ThreadPoolExecutor(max_workers=4) as pool:
        got=list(pool.map(lambda _:transform_batches(d,tf),range(4)))
    for plan,tensors in got:
        for a,b,x,y in zip(plans,plan,reference,tensors):
            assert np.array_equal(a,b)
            assert x.dtype==y.dtype==torch.float32 and torch.equal(x,y)


def test_descriptor_dtype_gate():
    try:exact_compare({'mask':np.array([True])},{'mask':np.array([1],np.uint8)})
    except AssertionError:pass
    else:raise AssertionError('Dtype drift accepted')
