"""Deterministic, bounded proxy for non-adjacent triangle self-intersections."""
import numpy as np


def _segment_hits_triangle(start, end, triangle, epsilon=1e-9):
    """Möller--Trumbore segment test; coplanar contacts deliberately excluded."""
    direction=end-start
    edge1=triangle[1]-triangle[0];edge2=triangle[2]-triangle[0]
    cross=np.cross(direction,edge2);det=float(edge1@cross)
    if abs(det)<epsilon:return False
    inverse=1./det;offset=start-triangle[0]
    u=float(offset@cross)*inverse
    if u < -epsilon or u > 1.+epsilon:return False
    q=np.cross(offset,edge1);v=float(direction@q)*inverse
    if v < -epsilon or u+v > 1.+epsilon:return False
    t=float(edge2@q)*inverse
    return -epsilon <= t <= 1.+epsilon


def _triangles_intersect(first, second):
    return any(_segment_hits_triangle(a,b,second) for a,b in zip(first,np.roll(first,-1,axis=0))) or \
           any(_segment_hits_triangle(a,b,first) for a,b in zip(second,np.roll(second,-1,axis=0)))


def triangle_intersection_proxy(vertices, faces, max_faces=2048, max_candidates=20000, seed=42):
    """Find a bounded sample of strict crossings using triangle AABB broad phase.

    Shared-vertex face pairs are excluded: they are normal mesh adjacency, not a
    surface artifact. The output is a proxy, not an exhaustive intersection test.
    """
    vertices=np.asarray(vertices,dtype=np.float64);faces=np.asarray(faces,dtype=np.int64)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3:
        raise ValueError('Expected vertices(n,3) and faces(m,3)')
    if not len(faces) or faces.min()<0 or faces.max()>=len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Invalid mesh arrays')
    rng=np.random.default_rng(seed)
    if len(faces)>max_faces:faces=faces[rng.choice(len(faces),max_faces,replace=False)]
    triangles=vertices[faces];low=triangles.min(1);high=triangles.max(1)
    order=np.argsort(low[:,0],kind='stable');active=[];pairs=intersections=0;involved=set()
    for current in order:
        active=[other for other in active if high[other,0]>=low[current,0]]
        for other in active:
            if pairs>=max_candidates:break
            if np.any(high[other,1:]<low[current,1:]) or np.any(high[current,1:]<low[other,1:]):continue
            if np.intersect1d(faces[other],faces[current],assume_unique=False).size:continue
            pairs+=1
            if _triangles_intersect(triangles[other],triangles[current]):
                intersections+=1;involved.update([other,current])
        if pairs>=max_candidates:break
        active.append(current)
    return {'sampled_faces':len(faces),'candidate_pairs':pairs,'intersecting_pairs':intersections,
        'intersecting_pair_ratio':intersections/max(pairs,1),
        'intersecting_face_ratio':len(involved)/max(len(faces),1),
        'candidate_cap_reached':float(pairs>=max_candidates)}


def intersection_features(vertices, faces):
    """Ten deterministic scale-aware features suitable for a small auxiliary slot."""
    result=triangle_intersection_proxy(vertices,faces)
    intersections=result['intersecting_pairs'];candidates=result['candidate_pairs']
    return np.asarray([
        np.log1p(result['sampled_faces']),np.log1p(candidates),np.log1p(intersections),
        result['intersecting_pair_ratio'],result['intersecting_face_ratio'],result['candidate_cap_reached'],
        intersections/max(np.sqrt(result['sampled_faces']),1),
        intersections/max(np.sqrt(candidates),1),
        np.log1p(intersections)/max(np.log1p(result['sampled_faces']),1),
        np.log1p(intersections)/max(np.log1p(candidates),1),
    ],dtype=np.float32)
