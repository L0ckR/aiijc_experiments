"""CPU-only PTv3 input study; no sparse model or checkpoint execution."""
import ast
import copy
import hashlib
from pathlib import Path
import numpy as np
from src.single19_dora_raw_policy import sample_raw_policy


def seed_for(item, branch):
    return int.from_bytes(hashlib.sha256(('ptv3-raw-v1:'+str(item)+':'+branch).encode()).digest()[:4], 'little')


def surface_samples(vertices, faces, item, count=10000):
    cloud, _, stats = sample_raw_policy(vertices, faces, item, count=count, normal_policy='face')
    normalized = cloud[:, :3].astype(np.float64)
    raw = normalized*stats['raw_encoder_scale'] + np.array(stats['raw_center'])
    return raw, cloud[:, 3:].copy(), stats


def pinned_transforms(path, item):
    tree = ast.parse(Path(path).read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name in ('GridSample', 'CenterShift', 'NormalizeColor')]
    if len(classes)!=3:
        raise ValueError('Pinned transform schema changed')
    for node in classes:
        node.decorator_list = []

    class LocalNumpy:
        random = np.random.RandomState(seed_for(item, 'grid'))

        def __getattr__(self, key):
            return getattr(np, key)

    namespace = dict(np=LocalNumpy(), copy=copy)
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def voxel_adapter(raw_xyz, normals, item, transform_path, policy='metric', grid_size=.02):
    xyz = np.asarray(raw_xyz, dtype=np.float64).copy()
    normal = np.asarray(normals, dtype=np.float32)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or xyz.shape!=normal.shape or not len(xyz):
        raise ValueError('Invalid point schema')
    if not np.isfinite(xyz).all() or not np.isfinite(normal).all() or grid_size<=0:
        raise ValueError('Invalid points/grid')
    if not np.allclose(np.linalg.norm(normal,axis=1),1,atol=1e-5):
        raise ValueError('Normals must be unit')
    original_extent = np.ptp(xyz,axis=0)
    original_center = (xyz.max(0)+xyz.min(0))/2
    scale = 1.
    if policy=='bbox_unit':
        scale = original_extent.max()/2
        if scale<=0:raise ValueError('Zero extent')
        xyz = (xyz-original_center)/scale
    elif policy!='metric':
        raise ValueError('Unknown scale policy')
    tf = pinned_transforms(transform_path,item)
    data = dict(coord=xyz, normal=normal.copy(), color=np.full_like(normal,127.5),
                sample_index=np.arange(len(xyz),dtype=np.int64))
    data = tf['CenterShift'](apply_z=True)(data)
    data = tf['GridSample'](grid_size=grid_size,hash_type='fnv',mode='train',
        keys=('coord','normal','color','sample_index'),return_grid_coord=True,return_inverse=True)(data)
    data = tf['CenterShift'](apply_z=False)(data)
    data = tf['NormalizeColor']()(data)
    feat = np.concatenate((data['color'],data['normal']),axis=1)
    depth = int(data['grid_coord'].max()).bit_length()
    stats = dict(input_points=len(raw_xyz),surviving_voxels=len(feat),retention=float(len(feat)/len(raw_xyz)),
        grid_size=grid_size,policy=policy,raw_sample_bbox_center=original_center.tolist(),
        raw_sample_extent=original_extent.tolist(),coordinate_divisor=float(scale),
        serialization_depth=depth,serialization_depth_supported=depth<=16,
        normalized_rgb_value=0.,unit_normals=True,no_mesh_repair=True,
        representative_selection='pinned GridSample mode=train using local item-seeded RandomState')
    result = dict(coord=data['coord'].astype(np.float32),feat=feat.astype(np.float32),
                  grid_coord=data['grid_coord'].astype(np.int32),
                  offset=np.array([len(feat)],np.int64),sample_index=data['sample_index'],inverse=data['inverse'])
    return result,stats


def patch_attention(q,k,v,patch_size):
    """Pinned non-Flash formula on already-ordered equal-length CPU patches."""
    import torch
    if q.shape!=k.shape or q.shape!=v.shape or q.ndim!=3 or q.shape[1]%patch_size:
        raise ValueError('Expected [heads,N,dim], N divisible by patch size')
    heads,n,dim=q.shape
    def split(x):return x.reshape(heads,n//patch_size,patch_size,dim).permute(1,0,2,3)
    output=torch.softmax((split(q)*(dim**-.5))@split(k).transpose(-2,-1),dim=-1)@split(v)
    return output.permute(1,0,2,3).reshape(heads,n,dim)
