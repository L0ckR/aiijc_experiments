import ast
from pathlib import Path
from src.training_contracts import microbatch_sizes,accumulation_weight

def test_larger_partial_window():
    sizes=microbatch_sizes(5461,2)
    assert len(sizes)==2731 and sizes[-3:]==[2,2,1]
    assert (len(sizes)+3)//4*3==2049
    weights=[accumulation_weight(i,sizes,4) for i in range(len(sizes)-3,len(sizes))]
    assert weights==[.4,.4,.2] and sum(weights)==1

def test_no_held_read_before_raw_complete_source_order():
    source=Path('scripts/train_dino_dense_depth_large.py').read_text();ast.parse(source)
    assert source.index("js(out/'raw_complete.json'")<source.index("yh=read_fit_labels")
    assert source.index("js(out/'calibration_complete.json'")<source.index("yh=read_fit_labels")
