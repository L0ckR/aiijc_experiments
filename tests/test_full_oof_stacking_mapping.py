import numpy as np
from scripts.full_oof_stacking import historical_reference

def test_historical_reference_maps_named_sources_after_reorder():
    p=np.zeros((1,11,5));p[:,:,0]=.1;p[:,:,1]=.2;p[:,:,2]=.3;p[:,:,3]=.4;p[:,:,4]=.9
    cfg={'source_names':['base_image','runA_image','runB_image','base_geometry','stat_v1_geometry'],'historical_weight_source_order':['base_image','runA_image','base_geometry','runB_image'],'historical_weights':np.tile([.1,.2,.3,.4],(11,1)).tolist()}
    named=historical_reference(p,cfg);positional=(p[:,:,:4]*np.asarray(cfg['historical_weights'])[None,:,:]).sum(2)
    assert np.allclose(named,.29)
    assert not np.allclose(named,positional)
