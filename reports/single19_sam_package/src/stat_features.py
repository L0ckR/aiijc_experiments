"""Bounded, deterministic, label-free statistical descriptors. No mesh repair on disk."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes, label
from scipy.spatial import cKDTree


def distribution(values, prefix):
    x = np.asarray(values, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return {prefix + '_available': 0.0}
    q = np.quantile(x, [.01, .05, .1, .25, .5, .75, .9, .95, .99])
    sd = x.std()
    z = (x - x.mean()) / max(sd, 1e-12)
    h = np.histogram(x, bins=16)[0].astype(float)
    h = h[h > 0] / len(x)
    result = dict(zip(['q01','q05','q10','q25','q50','q75','q90','q95','q99'], q))
    result.update(mean=x.mean(), std=sd, iqr=q[5]-q[3], mad=np.median(np.abs(x-q[4])),
                  skew=np.mean(z**3), kurtosis=np.mean(z**4)-3,
                  entropy=-np.sum(h*np.log(h)), available=1.)
    return {prefix+'_'+k: float(v) for k,v in result.items()}


def mesh_statistics(vertices, faces, seed=42):
    rng = np.random.default_rng(seed)
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError('Expected vertices Nx3 and triangular faces Mx3')
    finite = np.isfinite(v).all(1)
    integer = np.isfinite(f).all(1) & (f == np.floor(f)).all(1)
    valid = integer & (f >= 0).all(1) & (f < len(v)).all(1)
    f = f[valid].astype(np.int64)
    f = f[finite[f].all(1)]
    out = {'tri_nonfinite_vertices': float((~finite).mean()) if len(v) else 1.,
           'tri_invalid_faces': float(1-len(f)/max(len(faces),1)),
           'tri_sampled': float(len(f)>50000)}
    if not finite.any() or not len(f):
        return out
    lo = v[finite].min(0)
    scale = max(float(np.ptp(v[finite], axis=0).max()), 1e-12)
    v = (v-lo)/scale
    # Only local triangle distributions are sampled; never topology on sampled faces.
    if len(f)>50000:
        f = f[rng.choice(len(f), 50000, replace=False)]
    t = v[f]
    lengths = np.stack([np.linalg.norm(t[:,a]-t[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]],1)
    cross = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    da = np.linalg.norm(cross,axis=1)
    aspect = lengths.max(1)/np.maximum(lengths.min(1),1e-12)
    out.update(distribution(np.log1p(aspect),'tri_log_aspect'))
    out.update(distribution(2*np.sqrt(3)*da/np.maximum((lengths**2).sum(1),1e-12),'tri_regular'))
    out.update(distribution(np.log10(np.maximum(da*.5,1e-16)),'tri_log_area'))
    out.update(distribution(lengths.max(1),'tri_long_edge'))
    for threshold in [2,5,10,50]:
        out[f'tri_aspect_gt{threshold}'] = float((aspect>threshold).mean())
    normals = cross/np.maximum(da[:,None],1e-12)
    good = da>1e-12
    if good.any():
        n = normals[good]; w = da[good]/da[good].sum()
        moment = (n*w[:,None]).T@n
        out.update({f'tri_normal_eigen{i}':float(e) for i,e in enumerate(np.linalg.eigvalsh(moment))})
        for axis in range(3):
            out.update(distribution(n[:,axis],f'tri_normal{axis}'))
        out['tri_axis_aligned'] = float(np.sum(w*(np.abs(n).max(1)>.98)))
    # Area-uniform surface sampling avoids vertex-density/tessellation bias.
    if good.any():
        t=t[good]; da=da[good]
        chosen=rng.choice(len(t),4096,p=da/da.sum())
        uv=rng.random((4096,2)); uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
        points=t[chosen,0]+uv[:,0,None]*(t[chosen,1]-t[chosen,0])+uv[:,1,None]*(t[chosen,2]-t[chosen,0])
        tree=cKDTree(points)
        distance,indices=tree.query(points[:1024],k=64,workers=1)
        for k in [8,24,64]:
            local=points[indices[:,:k]]
            local=local-local.mean(1,keepdims=True)
            eig=np.maximum(np.linalg.eigvalsh(np.einsum('nki,nkj->nij',local,local)/k),0)
            a,b,c=eig[:,2],eig[:,1],eig[:,0]
            total=np.maximum(eig.sum(1),1e-16); a=np.maximum(a,1e-16)
            p=eig/total[:,None]
            features={'variation':c/total,'linearity':(a-b)/a,'planarity':(b-c)/a,
                      'sphericity':c/a,'entropy':-(p*np.log(np.maximum(p,1e-16))).sum(1),
                      'roughness':np.sqrt(c),'radius':distance[:,k-1]}
            for name,x in features.items():
                out.update(distribution(x,f'local_k{k}_{name}'))
    return out


def render_statistics(path):
    with Image.open(path) as image:
        image=image.convert('RGB'); width,height=image.size
        columns,rows=(3,2) if width>=height else (2,3)
        views=[np.asarray(image.crop((round(c*width/columns),round(r*height/rows),
                round((c+1)*width/columns),round((r+1)*height/rows))).resize((128,128)),dtype=float)/255
               for r in range(rows) for c in range(columns)]
    rows=[]
    for a in views:
        mask=(1-a.min(2))>.04
        components,n=label(mask)
        sizes=np.bincount(components.ravel())[1:]
        eroded=binary_erosion(mask)
        perimeter=(mask & ~eroded).sum()
        row={'occupancy':mask.mean(),'components':np.log1p(n),
             'largest':sizes.max()/max(mask.sum(),1) if n else 0.,
             'holes':(binary_fill_holes(mask)&~mask).mean(),
             'perimeter_area':perimeter/max(mask.sum(),1),
             'border':np.r_[mask[0],mask[-1],mask[:,0],mask[:,-1]].mean(),
             'compact':4*np.pi*mask.sum()/max(perimeter**2,1)}
        if mask.any():
            yy,xx=np.where(mask)
            row.update(center_x=xx.mean()/128,center_y=yy.mean()/128,
                       spread_x=xx.std()/128,spread_y=yy.std()/128)
        else:
            row.update(center_x=0.,center_y=0.,spread_x=0.,spread_y=0.)
        # Interior-only normal differences exclude silhouette/background edges.
        for delta in [1,2,4]:
            m=eroded[:,delta:]&eroded[:,:-delta]
            d=np.linalg.norm(a[:,delta:]-a[:,:-delta],axis=2)[m]
            row[f'gradient{delta}']=float(d.mean()) if len(d) else 0.
            row[f'gradient{delta}_q90']=float(np.quantile(d,.9)) if len(d) else 0.
        for channel in range(3):
            x=a[:,:,channel][mask]
            h=np.histogram(x,bins=16,range=(0,1))[0].astype(float)
            h=h[h>0]/max(len(x),1)
            row[f'normal{channel}_entropy']=float(-(h*np.log(h)).sum())
        rows.append(row)
    out={}
    for key in rows[0]:
        values=np.array([r[key] for r in rows])
        out.update({f'render_{key}_{s}':float(v) for s,v in
                   [('mean',values.mean()),('std',values.std()),('min',values.min()),('max',values.max())]})
        out.update({f'render_view{i}_{key}':float(v) for i,v in enumerate(values)})
    return out


def interactions(frame):
    """Within-object ratios; no target encoding or test-dependent transformations."""
    out={}
    for prefix in ['face_area','edge_length','vertex_radius','vertex_degree']:
        for num,den in [('std','mean'),('q90','median'),('max','median'),('q10','q90')]:
            a,b=frame[f'{prefix}_{num}'],frame[f'{prefix}_{den}']
            out[f'ratio_{prefix}_{num}_{den}']=a/b.where(b.abs()>1e-12)
    for a,b in [('surface_area','bbox_volume'),('signed_volume_abs','bbox_volume'),
                ('absolute_tetra_volume','signed_volume_abs'),('occupancy_std','occupancy_mean'),
                ('render_detail_mean','occupancy_mean'),('boundary_edge_ratio','manifold_edge_ratio')]:
        out[f'ratio_{a}_{b}']=frame[a]/frame[b].where(frame[b].abs()>1e-12)
    return out
