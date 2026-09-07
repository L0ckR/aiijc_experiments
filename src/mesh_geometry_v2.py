"""Full-face normalized geometry. No legacy columns or sampled topology.

Volume is available only for a valid closed, edge-manifold, consistently oriented
surface. It is an oriented enclosed-volume integral, not union volume of possibly
intersecting/nested disconnected shells. Meshes are never repaired on disk.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def mesh_geometry_v2(vertices, faces, *, chunk_size=65536, max_topology_faces=2_000_000):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError('Expected vertices[N,3], faces[M,3]')
    if chunk_size<1 or max_topology_faces<1:raise ValueError('Positive resource bounds required')
    finite_v=np.isfinite(v).all(1)
    finite_f=np.isfinite(f).all(1)
    integer_f=finite_f & (f==np.floor(f)).all(1)
    in_range=integer_f & (f>=0).all(1) & (f<len(v)).all(1)
    valid=in_range.copy()
    if in_range.any():valid[in_range]=finite_v[f[in_range].astype(np.int64)].all(1)
    r={'geom2_vertices':float(len(v)),'geom2_input_faces':float(len(f)),
       'geom2_nonfinite_vertex_count':float((~finite_v).sum()),
       'geom2_nonfinite_face_count':float((~finite_f).sum()),
       'geom2_fractional_face_count':float((finite_f & ~integer_f).sum()),
       'geom2_invalid_face_count':float((~valid).sum()),
       'geom2_valid_face_count':float(valid.sum()),'geom2_degenerate_face_count':0.,
       'geom2_normalization_available':0.,'geom2_topology_available':0.,
       'geom2_closed_oriented_volume_available':0.,'geom2_normalized_area':0.,
       'geom2_normalized_signed_enclosed_volume':float('nan'),
       'geom2_normalized_abs_enclosed_volume':float('nan')}
    if not valid.any():return r
    vf=f[valid].astype(np.int64);used=np.unique(vf);points=v[used]
    lo=points.min(0);extent=points.max(0)-lo;scale=float(extent.max())
    if not np.isfinite(scale) or scale<=0:return r
    # Subtraction before addition avoids overflow in bbox-center computation.
    vn=(v-lo)/scale-.5*extent/scale
    r['geom2_normalization_available']=1.
    area=0.;volume=0.;kept=[]
    for start in range(0,len(vf),chunk_size):
        ff=vf[start:start+chunk_size];t=vn[ff]
        cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);double=np.linalg.norm(cross,axis=1)
        good=double>1e-14
        r['geom2_degenerate_face_count']+=float((~good).sum())
        area+=float(double.sum(dtype=np.float64)*.5)
        volume+=float(np.einsum('ij,ij->i',t[:,0],cross).sum(dtype=np.float64)/6)
        kept.append(ff[good])
    r['geom2_normalized_area']=area
    # Raw integral is intentionally not exposed as a physical volume for open meshes.
    usable=np.concatenate(kept)
    r['geom2_topology_face_count']=float(len(usable))
    if not len(usable) or len(usable)>max_topology_faces:return r
    edge=np.concatenate([usable[:,[0,1]],usable[:,[1,2]],usable[:,[2,0]]])
    sign=np.where(edge[:,0]<edge[:,1],1,-1)
    canon=np.sort(edge,axis=1)
    unique,inverse,counts=np.unique(canon,axis=0,return_inverse=True,return_counts=True)
    signs=np.bincount(inverse,weights=sign,minlength=len(unique))
    manifold=counts==2;conflict=manifold & (signs!=0)
    u=np.unique(usable);mapping=np.full(len(v),-1,np.int64);mapping[u]=np.arange(len(u))
    graph=coo_matrix((np.ones(len(unique),np.uint8),(mapping[unique[:,0]],mapping[unique[:,1]])),shape=(len(u),len(u))).tocsr()
    ncomp,_=connected_components(graph,directed=False)
    dup=len(usable)-len(np.unique(np.sort(usable,axis=1),axis=0))
    r.update(geom2_topology_available=1.,geom2_used_vertices=float(len(u)),
             geom2_edges=float(len(unique)),geom2_components=float(ncomp),
             geom2_boundary_edge_count=float((counts==1).sum()),
             geom2_nonmanifold_edge_count=float((counts>2).sum()),
             geom2_orientation_conflict_edge_count=float(conflict.sum()),
             geom2_orientation_conflict_fraction=float(conflict.sum()/max(manifold.sum(),1)),
             geom2_duplicate_face_count=float(dup),
             geom2_euler_characteristic=float(len(u)-len(unique)+len(usable)))
    # A closed edge-manifold can still have a pinched/bow-tie vertex.
    # Connected components of face-corner links must be one cycle per vertex.
    vertex_ok=False
    r['geom2_closed_vertex_links_checked']=float(manifold.all())
    r['geom2_nonmanifold_vertex_count']=float('nan')
    if manifold.all():
        face_idx=np.tile(np.arange(len(usable)),3)
        local=np.repeat(np.arange(3),len(usable))
        corner_a=face_idx*3+local;corner_b=face_idx*3+(local+1)%3
        low_corner=np.where(edge[:,0]<edge[:,1],corner_a,corner_b)
        high_corner=np.where(edge[:,0]<edge[:,1],corner_b,corner_a)
        pairs=np.argsort(inverse,kind='stable').reshape(-1,2)
        left=np.r_[low_corner[pairs[:,0]],high_corner[pairs[:,0]]]
        right=np.r_[low_corner[pairs[:,1]],high_corner[pairs[:,1]]]
        links=coo_matrix((np.ones(len(left),np.uint8),(left,right)),shape=(usable.size,usable.size)).tocsr()
        _,component=connected_components(links,directed=False)
        vertex_components=np.unique(np.column_stack([usable.ravel(),component]),axis=0)
        _,link_counts=np.unique(vertex_components[:,0],return_counts=True)
        bad_vertices=int((link_counts!=1).sum());r['geom2_nonmanifold_vertex_count']=float(bad_vertices);vertex_ok=bad_vertices==0
    volume_ok=bool(manifold.all() and vertex_ok and not conflict.any() and not dup and
                   r['geom2_invalid_face_count']==0 and r['geom2_degenerate_face_count']==0)
    r['geom2_closed_oriented_volume_available']=float(volume_ok)
    if volume_ok:
        r['geom2_normalized_signed_enclosed_volume']=volume
        r['geom2_normalized_abs_enclosed_volume']=abs(volume)
    return r
