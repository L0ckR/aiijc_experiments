import ctypes
from pathlib import Path
import numpy as np
from src.single19_trellis_voxel import normalize_bbox
_lib=ctypes.CDLL(str(Path(__file__).with_name('voxel.so')))
_lib.voxel.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
_lib.voxel.restype=ctypes.c_int
def voxelize(vertices,faces):
    v=np.ascontiguousarray(normalize_bbox(vertices),dtype=np.float64)
    f=np.ascontiguousarray(faces,dtype=np.int64)
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v):raise ValueError('invalid faces')
    out=np.zeros((64,64,64),dtype=np.uint8)
    covered=_lib.voxel(v.ctypes.data,f.ctypes.data,len(f),out.ctypes.data)
    return out,covered
