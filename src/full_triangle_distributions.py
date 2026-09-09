"""Full-face counterpart of the 127 sampled nonlocal distribution columns.

The three legacy tri_* validation/sampling indicators are intentionally excluded;
this module returns geometric measurements only, leaving any matched control
indicators untouched. It does not compute or alter local point-cloud features.
"""
import numpy as np
from src.canonical_stat_features import canonical_order
from src.stat_features import distribution


def full_triangle_distributions(vertices, faces):
    v, f = canonical_order(vertices, faces)
    v = v.astype(np.float64)
    lo = v.min(0)
    scale = max(float(np.ptp(v, axis=0).max()), 1e-12)
    v = (v-lo)/scale
    t = v[f]
    lengths = np.stack([np.linalg.norm(t[:, a]-t[:, b], axis=1) for a, b in [(0, 1), (1, 2), (2, 0)]], 1)
    cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    da = np.linalg.norm(cross, axis=1)
    aspect = lengths.max(1)/np.maximum(lengths.min(1), 1e-12)
    result = {}
    result.update(distribution(np.log1p(aspect), 'tri_log_aspect'))
    result.update(distribution(2*np.sqrt(3)*da/np.maximum((lengths**2).sum(1), 1e-12), 'tri_regular'))
    result.update(distribution(np.log10(np.maximum(da*.5, 1e-16)), 'tri_log_area'))
    result.update(distribution(lengths.max(1), 'tri_long_edge'))
    for threshold in [2, 5, 10, 50]:
        result[f'tri_aspect_gt{threshold}'] = float((aspect > threshold).mean())
    good = da > 1e-12
    if not good.any():
        raise ValueError('No nondegenerate faces; full normal distributions unavailable')
    normals = cross/np.maximum(da[:, None], 1e-12)
    n = normals[good]
    weights = da[good]/da[good].sum()
    moment = (n*weights[:, None]).T@n
    result.update({f'tri_normal_eigen{i}': float(e) for i, e in enumerate(np.linalg.eigvalsh(moment))})
    for axis in range(3):
        result.update(distribution(n[:, axis], f'tri_normal{axis}'))
    result['tri_axis_aligned'] = float(np.sum(weights*(np.abs(n).max(1) > .98)))
    if len(result) != 127 or not np.isfinite(np.asarray(list(result.values()))).all():
        raise ValueError('Expected 127 finite full-face distribution features')
    return result
