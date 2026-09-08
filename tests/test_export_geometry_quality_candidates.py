import numpy as np
from scripts.export_geometry_quality_candidates import validate_packages

class Package:
    def __init__(self,data):self.data=data;self.files=list(data)
    def __getitem__(self,key):return self.data[key]

def test_actual_schema_mapping_and_alignment():
    oid=np.array([str(i) for i in range(8964)]);fold=np.repeat([0,1,2],[3003,2965,2996]);tid=np.array([f't{i}' for i in range(669)])
    o={'item_id':oid,'fold':fold};f={'item_id':tid[::-1]}
    mapping={'geom2':{'oof':'control_geom2','full':'geom2'},'global_geom2':{'oof':'global_geom2','full':'global_geom2'}}
    for m in mapping.values():
        for seed in (42,43):o[f"{m['oof']}_oof_{seed}"]=np.full((8964,11),.5);f[f"{m['full']}_test_{seed}"]=np.full((669,11),.5)
    op,tp=validate_packages(Package(o),Package(f),oid[:3003],tid,mapping)
    assert np.array_equal(op,np.arange(3003));assert np.array_equal(tid[::-1][tp],tid)

def test_wrong_unmapped_geom2_key_is_rejected():
    oid=np.array([str(i) for i in range(8964)]);fold=np.repeat([0,1,2],[3003,2965,2996]);tid=np.array([f't{i}' for i in range(669)])
    o={'item_id':oid,'fold':fold,'geom2_oof_42':np.full((8964,11),.5),'geom2_oof_43':np.full((8964,11),.5)};f={'item_id':tid,'geom2_test_42':np.full((669,11),.5),'geom2_test_43':np.full((669,11),.5)}
    try:validate_packages(Package(o),Package(f),oid[:3003],tid,{'geom2':{'oof':'control_geom2','full':'geom2'}})
    except ValueError as e:assert 'schema key' in str(e)
    else:raise AssertionError('wrong OOF schema accepted')
